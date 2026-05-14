"""Base runner for on-policy algorithms."""

import time
import numpy as np
import torch
import setproctitle
from gym.spaces import Box
from harl.common.valuenorm import ValueNorm
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics.v_critic import VCritic
from harl.algorithms.fm import FMManager
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config
from harl.envs import LOGGER_REGISTRY


class OnPolicyBaseRunner:
    """Base runner for on-policy algorithms."""

    def __init__(self, args, algo_args, env_args):
        """Initialize the OnPolicyBaseRunner class.
        Args:
            args: command-line arguments parsed by argparse. Three keys: algo, env, exp_name.
            algo_args: arguments related to algo, loaded from config file and updated with unparsed command-line arguments.
            env_args: arguments related to env, loaded from config file and updated with unparsed command-line arguments.
        """
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args

        self.hidden_sizes = algo_args["model"]["hidden_sizes"]
        self.rnn_hidden_size = self.hidden_sizes[-1]
        self.recurrent_n = algo_args["model"]["recurrent_n"]
        self.action_aggregation = algo_args["algo"]["action_aggregation"]
        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]
        self.use_fm = env_args.get("use_fm", False)
        self.use_multi_horizon_fm = env_args.get("use_multi_horizon_fm", False)
        self.multi_horizon_fm_steps = env_args.get("multi_horizon_fm_steps", 10)
        self.train_fm = env_args.get("train_fm", False)
        self.use_fm_critic = env_args.get("use_fm_critic", False)
        self.freeze_fm_for_critic = env_args.get("freeze_fm_for_critic", True)
        self.fm_critic_detach = env_args.get("fm_critic_detach", True)
        self.use_aux_value_heads = env_args.get("use_aux_value_heads", False)
        self.aux_value_loss_coef = env_args.get("aux_value_loss_coef", 0.1)
        self.aux_value_gamma = env_args.get("aux_value_gamma", 0.99)
        self.fm_sequence_embed_dim = env_args.get("fm_sequence_embed_dim", 64)
        self.fm_sequence_encoder_type = env_args.get(
            "fm_sequence_encoder_type", "mlp"
        )
        self.fm_debug = env_args.get("fm_debug", False)
        self.fm_grad_debug = env_args.get("fm_grad_debug", False)
        self.fm_grad_debug_interval_episodes = env_args.get(
            "fm_grad_debug_interval_episodes", 50
        )
        self.fm_update_interval = env_args.get("fm_update_interval", 5)
        self.fm_stop_relative_error = env_args.get("fm_stop_relative_error", 0.05)
        self.fm_resume_relative_error = env_args.get(
            "fm_resume_relative_error",
            max(self.fm_stop_relative_error, 0.06),
        )
        self.fm_feature_scale = env_args.get("fm_feature_scale", 1.0)
        self.use_fm_target_normalization = env_args.get(
            "use_fm_target_normalization", False
        )
        self.fm_target_norm_std_floor = env_args.get(
            "fm_target_norm_std_floor", 1e-3
        )
        if self.fm_update_interval < 1:
            raise ValueError("fm_update_interval must be >= 1.")
        if self.fm_grad_debug_interval_episodes < 1:
            raise ValueError("fm_grad_debug_interval_episodes must be >= 1.")
        self.fgs_alpha = env_args.get("fgs_alpha", 1.0)
        self.fgs_beta = env_args.get("fgs_beta", 0.1)
        self.fgs_gamma = env_args.get("fgs_gamma", 100.0)
        self.fm_grad_debug_skip_reason_printed = False
        self.fm_env_name = env_args.get("scenario", args["env"])
        self.fm_body_state_dim = None
        self.fm_action_dims = None
        self.fm_total_action_dim = None
        self.fm_feature_dim = None
        self.original_critic_obs_dim = None
        self.original_critic_input_dim = None
        self.current_share_obs_raw = None
        self.fm_model = None
        self.fm_trainer = None
        self.fm_updates_paused = False
        self.last_fm_monitor_error = None
        self.episode = 0
        self.total_episodes = 0
        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        if not self.algo_args["render"]["use_render"]:  # train, not render
            self.run_dir, self.log_dir, self.save_dir, self.writter = init_dir(
                args["env"],
                env_args,
                args["algo"],
                args["exp_name"],
                algo_args["seed"]["seed"],
                logger_path=algo_args["logger"]["log_dir"],
            )
            save_config(args, algo_args, env_args, self.run_dir)
        # set the title of the process
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # set the config of env
        if self.algo_args["render"]["use_render"]:  # make envs for rendering
            (
                self.envs,
                self.manual_render,
                self.manual_expand_dims,
                self.manual_delay,
                self.env_num,
            ) = make_render_env(args["env"], algo_args["seed"]["seed"], env_args)
        else:  # make envs for training and evaluation
            self.envs = make_train_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["train"]["n_rollout_threads"],
                env_args,
            )
            self.eval_envs = (
                make_eval_env(
                    args["env"],
                    algo_args["seed"]["seed"],
                    algo_args["eval"]["n_eval_rollout_threads"],
                    env_args,
                )
                if algo_args["eval"]["use_eval"]
                else None
            )
        self.num_agents = get_num_agents(args["env"], env_args, self.envs)

        print("share_observation_space: ", self.envs.share_observation_space)
        print("observation_space: ", self.envs.observation_space)
        print("action_space: ", self.envs.action_space)

        self.fm_manager = FMManager(
            args,
            algo_args,
            env_args,
            self.envs.observation_space,
            self.envs.share_observation_space,
            self.envs.action_space,
            self.state_type,
            self.num_agents,
            self.device,
        )
        self.use_fm = self.fm_manager.use_fm
        self.use_multi_horizon_fm = self.fm_manager.use_multi_horizon_fm
        self.multi_horizon_fm_steps = self.fm_manager.multi_horizon_fm_steps
        self.train_fm = self.fm_manager.train_fm_enabled
        self.use_fm_critic = self.fm_manager.use_fm_critic
        self.freeze_fm_for_critic = self.fm_manager.freeze_fm_for_critic
        self.fm_critic_detach = self.fm_manager.fm_critic_detach
        self.use_aux_value_heads = self.fm_manager.use_aux_value_heads
        self.aux_value_loss_coef = self.fm_manager.aux_value_loss_coef
        self.aux_value_gamma = self.fm_manager.aux_value_gamma
        self.fm_sequence_embed_dim = self.fm_manager.fm_sequence_embed_dim
        self.fm_sequence_encoder_type = self.fm_manager.fm_sequence_encoder_type
        self.fm_debug = self.fm_manager.fm_debug
        self.fm_grad_debug = self.fm_manager.fm_grad_debug
        self.fm_grad_debug_interval_episodes = (
            self.fm_manager.fm_grad_debug_interval_episodes
        )
        self.fm_update_interval = self.fm_manager.fm_update_interval
        self.fm_stop_relative_error = self.fm_manager.fm_stop_relative_error
        self.fm_resume_relative_error = self.fm_manager.fm_resume_relative_error
        self.fm_feature_scale = self.fm_manager.fm_feature_scale
        self.use_fm_target_normalization = (
            self.fm_manager.use_fm_target_normalization
        )
        self.fm_target_norm_std_floor = self.fm_manager.fm_target_norm_std_floor
        self.fgs_alpha = self.fm_manager.fgs_alpha
        self.fgs_beta = self.fm_manager.fgs_beta
        self.fgs_gamma = self.fm_manager.fgs_gamma
        self.fm_body_state_dim = self.fm_manager.fm_body_state_dim
        self.fm_action_dims = self.fm_manager.fm_action_dims
        self.fm_total_action_dim = self.fm_manager.fm_total_action_dim
        self.fm_feature_dim = self.fm_manager.fm_feature_dim
        self.fm_model = self.fm_manager.fm_model
        self.fm_trainer = self.fm_manager.fm_trainer
        self.fm_updates_paused = self.fm_manager.updates_paused
        self.last_fm_monitor_error = self.fm_manager.last_monitor_error
        if self.use_fm and self.use_fm_critic and (
            not self.freeze_fm_for_critic or not self.fm_critic_detach
        ):
            print(
                "use_fm_critic requires frozen detached FM features; forcing no-grad detached critic features."
            )
        if not self.use_fm and self.fm_debug:
            print("fm_debug is ignored because use_fm is False.")
        if self.fm_grad_debug and not self.use_fm:
            print(
                "[FM Critic Sensitivity] skipped: use_fm is False, so FM diagnostics are disabled."
            )
            self.fm_grad_debug_skip_reason_printed = True
        elif self.fm_grad_debug and not self.use_fm_critic:
            print(
                "[FM Critic Sensitivity] skipped: use_fm_critic is False, so FM critic diagnostics are disabled."
            )
            self.fm_grad_debug_skip_reason_printed = True

        # actor
        if self.share_param:
            self.actor = []
            agent = ALGO_REGISTRY[args["algo"]](
                {**algo_args["model"], **algo_args["algo"]},
                self.envs.observation_space[0],
                self.envs.action_space[0],
                device=self.device,
            )
            self.actor.append(agent)
            for agent_id in range(1, self.num_agents):
                assert (
                    self.envs.observation_space[agent_id]
                    == self.envs.observation_space[0]
                ), "Agents have heterogeneous observation spaces, parameter sharing is not valid."
                assert (
                    self.envs.action_space[agent_id] == self.envs.action_space[0]
                ), "Agents have heterogeneous action spaces, parameter sharing is not valid."
                self.actor.append(self.actor[0])
        else:
            self.actor = []
            for agent_id in range(self.num_agents):
                agent = ALGO_REGISTRY[args["algo"]](
                    {**algo_args["model"], **algo_args["algo"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                    device=self.device,
                )
                self.actor.append(agent)

        if self.algo_args["render"]["use_render"] is False:  # train, not render
            self.actor_buffer = []
            for agent_id in range(self.num_agents):
                ac_bu = OnPolicyActorBuffer(
                    {**algo_args["train"], **algo_args["model"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                )
                self.actor_buffer.append(ac_bu)

            share_observation_space = self.envs.share_observation_space[0]
            self.original_critic_obs_dim = share_observation_space.shape[0]
            self.original_critic_input_dim = self.original_critic_obs_dim
            critic_extra_dim = 0
            if self.use_fm_critic:
                critic_extra_dim = self.fm_feature_dim
            critic_observation_space = Box(
                low=-10,
                high=10,
                shape=(self.original_critic_obs_dim + critic_extra_dim,),
            )
            critic_args = self.fm_manager.configure_critic_args(
                {**algo_args["model"], **algo_args["algo"]},
                self.original_critic_obs_dim,
            )
            self.critic = VCritic(
                critic_args,
                critic_observation_space,
                device=self.device,
            )
            self.fm_manager.attach_critic(self.critic, self.original_critic_obs_dim)
            if self.state_type == "EP":
                # EP stands for Environment Provided, as phrased by MAPPO paper.
                # In EP, the global states for all agents are the same.
                self.critic_buffer = OnPolicyCriticBufferEP(
                    self.fm_manager.configure_buffer_args(
                        {**algo_args["train"], **algo_args["model"], **algo_args["algo"]}
                    ),
                    critic_observation_space,
                )
            elif self.state_type == "FP":
                # FP stands for Feature Pruned, as phrased by MAPPO paper.
                # In FP, the global states for all agents are different, and thus needs the dimension of the number of agents.
                self.critic_buffer = OnPolicyCriticBufferFP(
                    self.fm_manager.configure_buffer_args(
                        {**algo_args["train"], **algo_args["model"], **algo_args["algo"]}
                    ),
                    critic_observation_space,
                    self.num_agents,
                )
            else:
                raise NotImplementedError
            self.critic_buffer.fm_manager = self.fm_manager

            if self.algo_args["train"]["use_valuenorm"] is True:
                self.value_normalizer = ValueNorm(1, device=self.device)
            else:
                self.value_normalizer = None

            self.logger = LOGGER_REGISTRY[args["env"]](
                args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
            )
            self.logger.fm_manager = self.fm_manager
        if self.algo_args["train"]["model_dir"] is not None:  # restore model
            self.restore()

    def run(self):
        """Run the training (or rendering) pipeline."""
        if self.algo_args["render"]["use_render"] is True:
            self.render()
            return
        print("start running")
        self.warmup()

        episodes = (
            int(self.algo_args["train"]["num_env_steps"])
            // self.algo_args["train"]["episode_length"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        self.total_episodes = episodes

        self.logger.init(episodes)  # logger callback at the beginning of training

        for episode in range(1, episodes + 1):
            self.episode = episode
            if self.algo_args["train"][
                "use_linear_lr_decay"
            ]:  # linear decay of learning rate
                if self.share_param:
                    self.actor[0].lr_decay(episode, episodes)
                else:
                    for agent_id in range(self.num_agents):
                        self.actor[agent_id].lr_decay(episode, episodes)
                self.critic.lr_decay(episode, episodes)

            self.logger.episode_init(
                episode
            )  # logger callback at the beginning of each episode

            self.prep_rollout()  # change to eval mode
            for step in range(self.algo_args["train"]["episode_length"]):
                # Sample actions from actors and values from critics
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = self.collect(step)
                # actions: (n_threads, n_agents, action_dim)
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                # obs: (n_threads, n_agents, obs_dim)
                # share_obs: (n_threads, n_agents, share_obs_dim)
                # rewards: (n_threads, n_agents, 1)
                # dones: (n_threads, n_agents)
                # infos: (n_threads)
                # available_actions: (n_threads, ) of None or (n_threads, n_agents, action_number)
                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )

                self.logger.per_step(data)  # logger callback at each step

                self.insert(data)  # insert data into buffer

            fm_train_info = self.maybe_train_flow_matching()
            self.logger.latest_fm_status = (
                fm_train_info.get("fm_status", "") if fm_train_info is not None else ""
            )
            self.maybe_debug_flow_matching_data(fm_train_info)

            # compute return and update network
            self.compute()
            self.maybe_log_fm_grad_sensitivity()
            self.prep_training()  # change to train mode

            actor_train_infos, critic_train_info = self.train()
            critic_train_info.update(self.summarize_fm_train_info(fm_train_info))
            critic_train_info.update(self.maybe_compute_fgs())

            log_due = episode % self.algo_args["train"]["log_interval"] == 0
            eval_due = episode % self.algo_args["train"]["eval_interval"] == 0
            defer_eval_to_episode_log = (
                self.args["env"] == "mamujoco"
                and log_due
                and eval_due
                and self.algo_args["eval"]["use_eval"]
            )

            if log_due:
                self.logger.current_train_end_time = time.time()

            if defer_eval_to_episode_log:
                self.logger.defer_eval_summary_to_episode_log = True
                self.prep_rollout()
                self.eval()
                self.save()
                self.logger.episode_log(
                    actor_train_infos,
                    critic_train_info,
                    self.actor_buffer,
                    self.critic_buffer,
                )
            else:
                # log information
                if log_due:
                    self.logger.episode_log(
                        actor_train_infos,
                        critic_train_info,
                        self.actor_buffer,
                        self.critic_buffer,
                    )

                # eval
                if eval_due:
                    if self.algo_args["eval"]["use_eval"]:
                        self.logger.defer_eval_summary_to_episode_log = False
                        self.prep_rollout()
                        self.eval()
                    self.save()

            self.after_update()

    def warmup(self):
        """Warm up the replay buffer."""
        # reset env
        obs, share_obs, available_actions = self.envs.reset()
        self.current_share_obs_raw = share_obs.copy()
        # replay buffer
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].obs[0] = obs[:, agent_id].copy()
            if self.actor_buffer[agent_id].available_actions is not None:
                self.actor_buffer[agent_id].available_actions[0] = available_actions[
                    :, agent_id
                ].copy()
        if self.use_fm_critic:
            zero_fm_feature = self.get_zero_fm_feature()
            self.critic_buffer.share_obs[0] = self.build_critic_input(
                self.get_current_share_obs(),
                zero_fm_feature,
            )
            self.critic_buffer.fm_features[0] = zero_fm_feature.copy()
        elif self.state_type == "EP":
            self.critic_buffer.share_obs[0] = share_obs[:, 0].copy()
        elif self.state_type == "FP":
            self.critic_buffer.share_obs[0] = share_obs.copy()
        if self.use_fm:
            self.critic_buffer.body_states[0] = self.get_current_body_state().copy()

    @torch.no_grad()
    def collect(self, step):
        """Collect actions and values from actors and critics.
        Args:
            step: step in the episode.
        Returns:
            values, actions, action_log_probs, rnn_states, rnn_states_critic
        """
        # collect actions, action_log_probs, rnn_states from n actors
        action_collector = []
        action_log_prob_collector = []
        rnn_state_collector = []
        for agent_id in range(self.num_agents):
            action, action_log_prob, rnn_state = self.actor[agent_id].get_actions(
                self.actor_buffer[agent_id].obs[step],
                self.actor_buffer[agent_id].rnn_states[step],
                self.actor_buffer[agent_id].masks[step],
                self.actor_buffer[agent_id].available_actions[step]
                if self.actor_buffer[agent_id].available_actions is not None
                else None,
            )
            action_collector.append(_t2n(action))
            action_log_prob_collector.append(_t2n(action_log_prob))
            rnn_state_collector.append(_t2n(rnn_state))
        # (n_agents, n_threads, dim) -> (n_threads, n_agents, dim)
        actions = np.array(action_collector).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_prob_collector).transpose(1, 0, 2)
        rnn_states = np.array(rnn_state_collector).transpose(1, 0, 2, 3)

        # collect values, rnn_states_critic from 1 critic
        fm_feature = None
        if self.use_fm_critic:
            body_history = self.get_fm_body_history(step)
            action_all = self.flatten_joint_actions(actions)
            fm_feature = self.infer_fm_feature(body_history, action_all)
            critic_input = self.build_critic_input(self.get_current_share_obs(), fm_feature)
            self.store_current_critic_input(step, critic_input, fm_feature)
        if self.state_type == "EP":
            critic_share_obs = (
                self.critic_buffer.share_obs[step]
                if not self.use_fm_critic
                else critic_input
            )
            value, rnn_state_critic = self.critic.get_values(
                critic_share_obs,
                self.critic_buffer.rnn_states_critic[step],
                self.critic_buffer.masks[step],
            )
            # (n_threads, dim)
            values = _t2n(value)
            rnn_states_critic = _t2n(rnn_state_critic)
        elif self.state_type == "FP":
            critic_share_obs = (
                self.critic_buffer.share_obs[step]
                if not self.use_fm_critic
                else critic_input
            )
            value, rnn_state_critic = self.critic.get_values(
                np.concatenate(critic_share_obs),
                np.concatenate(self.critic_buffer.rnn_states_critic[step]),
                np.concatenate(self.critic_buffer.masks[step]),
            )  # concatenate (n_threads, n_agents, dim) into (n_threads * n_agents, dim)
            # split (n_threads * n_agents, dim) into (n_threads, n_agents, dim)
            values = np.array(
                np.split(_t2n(value), self.algo_args["train"]["n_rollout_threads"])
            )
            rnn_states_critic = np.array(
                np.split(
                    _t2n(rnn_state_critic), self.algo_args["train"]["n_rollout_threads"]
                )
            )

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        """Insert data into buffer."""
        (
            obs,  # (n_threads, n_agents, obs_dim)
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            available_actions,  # (n_threads, ) of None or (n_threads, n_agents, action_number)
            values,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
            actions,  # (n_threads, n_agents, action_dim)
            action_log_probs,  # (n_threads, n_agents, action_dim)
            rnn_states,  # (n_threads, n_agents, dim)
            rnn_states_critic,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        body_state = None
        action_all = None
        fm_feature = None
        if self.use_fm:
            body_state = self.get_current_body_state()
            action_all = self.flatten_joint_actions(actions)
            if self.use_fm_critic:
                fm_feature = self.critic_buffer.fm_features[self.critic_buffer.step].copy()
        rnn_states[
            dones_env == True
        ] = np.zeros(  # if env is done, then reset rnn_state to all zero
            (
                (dones_env == True).sum(),
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )

        # If env is done, then reset rnn_state_critic to all zero
        if self.state_type == "EP":
            rnn_states_critic[dones_env == True] = np.zeros(
                ((dones_env == True).sum(), self.recurrent_n, self.rnn_hidden_size),
                dtype=np.float32,
            )
        elif self.state_type == "FP":
            rnn_states_critic[dones_env == True] = np.zeros(
                (
                    (dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

        # masks use 0 to mask out threads that just finish.
        # this is used for denoting at which point should rnn state be reset
        masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        masks[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # active_masks use 0 to mask out agents that have died
        active_masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        active_masks[dones == True] = np.zeros(
            ((dones == True).sum(), 1), dtype=np.float32
        )
        active_masks[dones_env == True] = np.ones(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # bad_masks use 0 to denote truncation and 1 to denote termination
        if self.state_type == "EP":
            bad_masks = np.array(
                [
                    [0.0]
                    if "bad_transition" in info[0].keys()
                    and info[0]["bad_transition"] == True
                    else [1.0]
                    for info in infos
                ]
            )
        elif self.state_type == "FP":
            bad_masks = np.array(
                [
                    [
                        [0.0]
                        if "bad_transition" in info[agent_id].keys()
                        and info[agent_id]["bad_transition"] == True
                        else [1.0]
                        for agent_id in range(self.num_agents)
                    ]
                    for info in infos
                ]
            )

        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].insert(
                obs[:, agent_id],
                rnn_states[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                masks[:, agent_id],
                active_masks[:, agent_id],
                available_actions[:, agent_id]
                if available_actions[0] is not None
                else None,
            )

        if self.state_type == "EP":
            next_share_obs = share_obs[:, 0].copy()
            if self.use_fm_critic:
                next_share_obs = self.build_zero_aux_critic_input(next_share_obs)
            self.critic_buffer.insert(
                next_share_obs,
                rnn_states_critic,
                values,
                rewards[:, 0],
                masks[:, 0],
                bad_masks,
                body_state=body_state,
                action_all=action_all,
                dones_env=dones_env,
                fm_feature=fm_feature,
            )
        elif self.state_type == "FP":
            next_share_obs = share_obs.copy()
            if self.use_fm_critic:
                next_share_obs = self.build_zero_aux_critic_input(next_share_obs)
            self.critic_buffer.insert(
                next_share_obs,
                rnn_states_critic,
                values,
                rewards,
                masks,
                bad_masks,
                body_state=body_state,
                action_all=action_all,
                dones_env=dones_env,
                fm_feature=fm_feature,
            )
        self.current_share_obs_raw = share_obs.copy()

    @torch.no_grad()
    def compute(self):
        """Compute returns and advantages.
        Compute critic evaluation of the last state,
        and then let buffer compute returns, which will be used during training.
        """
        self.refresh_final_critic_input()
        if self.state_type == "EP":
            next_value, _ = self.critic.get_values(
                self.critic_buffer.share_obs[-1],
                self.critic_buffer.rnn_states_critic[-1],
                self.critic_buffer.masks[-1],
            )
            next_value = _t2n(next_value)
        elif self.state_type == "FP":
            next_value, _ = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[-1]),
                np.concatenate(self.critic_buffer.rnn_states_critic[-1]),
                np.concatenate(self.critic_buffer.masks[-1]),
            )
            next_value = np.array(
                np.split(_t2n(next_value), self.algo_args["train"]["n_rollout_threads"])
            )
        self.critic_buffer.compute_returns(next_value, self.value_normalizer)
        self.critic_buffer.prepare_aux_value_targets(self.value_normalizer)

    def train(self):
        """Train the model."""
        raise NotImplementedError

    def get_current_body_state(self):
        """Fetch the current per-env body state for supported FM tasks."""
        if not self.use_fm:
            raise RuntimeError("get_current_body_state requires use_fm=True.")
        return self.envs.get_body_state().astype(np.float32)

    def get_current_share_obs(self):
        """Return the current raw centralized observation before FM concatenation."""
        if self.current_share_obs_raw is None:
            raise RuntimeError("Current share_obs is not initialized.")
        if self.state_type == "EP":
            return self.current_share_obs_raw[:, 0].copy()
        return self.current_share_obs_raw.copy()

    def get_body_state_debug_info(self):
        """Fetch raw qpos/qvel/body_state for manual body-state validation."""
        if not self.use_fm:
            raise RuntimeError("get_body_state_debug_info requires use_fm=True.")
        return self.envs.get_body_state_debug_info()

    def get_fm_body_history(self, state_index):
        """Build the latest H-step body-state history for each rollout thread."""
        if not self.use_fm:
            raise RuntimeError("get_fm_body_history requires use_fm=True.")
        return self.fm_manager.build_body_history(self.critic_buffer, state_index)

    def flatten_joint_actions(self, actions):
        """Flatten per-agent continuous actions into a joint action vector."""
        if not self.use_fm:
            raise RuntimeError("flatten_joint_actions requires use_fm=True.")
        return self.fm_manager.flatten_joint_actions(actions)

    @torch.no_grad()
    def collect_actions_for_fm(self, step):
        """Collect flattened joint actions for final-state FM critic features."""
        action_collector = []
        for agent_id in range(self.num_agents):
            action, _, _ = self.actor[agent_id].get_actions(
                self.actor_buffer[agent_id].obs[step],
                self.actor_buffer[agent_id].rnn_states[step],
                self.actor_buffer[agent_id].masks[step],
                self.actor_buffer[agent_id].available_actions[step]
                if self.actor_buffer[agent_id].available_actions is not None
                else None,
            )
            action_collector.append(_t2n(action))
        return self.flatten_joint_actions(
            np.array(action_collector).transpose(1, 0, 2)
        )

    @torch.no_grad()
    def infer_fm_feature(self, body_history, action_all):
        """Infer detached FM critic features from the frozen FM model.

        The FM model predicts a path-velocity target, i.e. a body-state delta
        target rather than a physical velocity. When FM target normalization is
        enabled, rollout inference normalizes the FM input history and then
        denormalizes the FM prediction back to the original delta scale before
        the critic consumes it.
        """
        if not self.use_fm_critic:
            raise RuntimeError("infer_fm_feature requires use_fm_critic=True.")
        return self.fm_manager.build_critic_features(
            self.get_current_share_obs(),
            body_history,
            action_all,
            detach_fm=True,
        )

    def get_zero_fm_feature(self):
        """Return a zero FM auxiliary feature with rollout-thread batch size."""
        return self.fm_manager.get_zero_fm_feature(
            self.algo_args["train"]["n_rollout_threads"]
        )

    def build_zero_aux_critic_input(self, share_obs):
        """Append zero-valued auxiliary critic features with correct dimensions."""
        return self.fm_manager.build_zero_aux_critic_input(share_obs)

    def refresh_final_critic_input(self):
        """Store the final rollout-step FM critic features before return computation."""
        if not self.use_fm_critic:
            return
        final_step = self.algo_args["train"]["episode_length"]
        final_action_all = self.collect_actions_for_fm(final_step)
        final_body_history = self.get_fm_body_history(final_step)
        final_fm_feature = self.infer_fm_feature(final_body_history, final_action_all)
        final_critic_input = self.build_critic_input(
            self.get_current_share_obs(), final_fm_feature
        )
        self.critic_buffer.share_obs[-1] = final_critic_input.copy()
        self.critic_buffer.fm_features[-1] = final_fm_feature.copy()

    def build_critic_input(self, share_obs, fm_feature):
        """Concatenate FM features onto centralized critic inputs."""
        return self.fm_manager.build_critic_input(share_obs, fm_feature)

    def store_current_critic_input(self, step, critic_input, fm_feature):
        """Persist rollout-time FM critic inputs for stable critic updates."""
        self.critic_buffer.share_obs[step] = critic_input.copy()
        self.critic_buffer.fm_features[step] = fm_feature.copy()

    def maybe_train_flow_matching(self):
        """Train the FM model from the current rollout when enabled."""
        if not self.use_fm:
            return None
        fm_samples = self.fm_manager.build_samples(self.critic_buffer)
        fm_train_info = self.fm_manager.train_fm(fm_samples, self.episode)
        self.fm_updates_paused = self.fm_manager.updates_paused
        self.last_fm_monitor_error = self.fm_manager.last_monitor_error
        return fm_train_info

    def summarize_fm_train_info(self, fm_train_info):
        """Return scalar FM metrics for HARL logging directories."""
        return self.fm_manager.summarize_fm_info(fm_train_info)

    def maybe_compute_fgs(self):
        """Compute the FM Guidance Score from the current rollout buffer."""
        if not self.use_fm:
            return {}
        return self.fm_manager.compute_fgs(self.critic_buffer)

    def maybe_log_fm_grad_sensitivity(self):
        """Log critic sensitivity to detached FM pred_velocity features."""
        if not self.fm_grad_debug:
            return
        if not self.use_fm:
            if not self.fm_grad_debug_skip_reason_printed:
                print(
                    "[FM Critic Sensitivity] skipped: use_fm is False, so FM diagnostics are disabled."
                )
                self.fm_grad_debug_skip_reason_printed = True
            return
        if not self.use_fm_critic:
            if not self.fm_grad_debug_skip_reason_printed:
                print(
                    "[FM Critic Sensitivity] skipped: use_fm_critic is False, so FM critic diagnostics are disabled."
                )
                self.fm_grad_debug_skip_reason_printed = True
            return
        if self.episode % self.fm_grad_debug_interval_episodes != 0:
            return

        total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        critic_was_training = self.critic.critic.training
        self.critic.critic.eval()

        try:
            share_obs_batch = self.critic_buffer.share_obs[:-1]
            raw_share_obs = share_obs_batch[..., : self.original_critic_obs_dim]
            pred_velocity = torch.as_tensor(
                self.critic_buffer.fm_features[:-1],
                device=self.device,
                dtype=torch.float32,
            )
            pred_velocity_for_grad = (
                pred_velocity.detach().clone().requires_grad_(True)
            )
            raw_share_obs_t = torch.as_tensor(
                raw_share_obs, device=self.device, dtype=torch.float32
            ).detach()
            rnn_states_t = torch.as_tensor(
                self.critic_buffer.rnn_states_critic[:-1],
                device=self.device,
                dtype=torch.float32,
            )
            masks_t = torch.as_tensor(
                self.critic_buffer.masks[:-1],
                device=self.device,
                dtype=torch.float32,
            )

            if self.state_type == "EP":
                critic_input_for_grad = torch.cat(
                    (raw_share_obs_t, pred_velocity_for_grad), dim=-1
                )
            else:
                pred_velocity_expanded = pred_velocity_for_grad.unsqueeze(2).expand(
                    -1, -1, self.num_agents, -1
                )
                critic_input_for_grad = torch.cat(
                    (raw_share_obs_t, pred_velocity_expanded), dim=-1
                )

            critic_input_for_grad = critic_input_for_grad.reshape(
                -1, critic_input_for_grad.shape[-1]
            )
            rnn_states_t = rnn_states_t.reshape(-1, *rnn_states_t.shape[-2:])
            masks_t = masks_t.reshape(-1, masks_t.shape[-1])

            values, _ = self.critic.critic(
                critic_input_for_grad, rnn_states_t, masks_t
            )
            grad = torch.autograd.grad(
                outputs=values.sum(),
                inputs=pred_velocity_for_grad,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0]

            grad_flat = grad.reshape(-1, grad.shape[-1])
            fm_grad_abs_mean = float(grad_flat.abs().mean().item())
            fm_grad_l2_mean = float(grad_flat.norm(dim=-1).mean().item())
            fm_grad_abs_max = float(grad_flat.abs().max().item())
            fm_grad_per_dim = (
                grad_flat.abs().mean(dim=0).detach().cpu().numpy().astype(np.float32)
            )

            with torch.no_grad():
                pred_velocity_for_shift = pred_velocity.detach()
                zero_fm = torch.zeros_like(pred_velocity_for_shift)

                if self.state_type == "EP":
                    critic_input_fm = torch.cat(
                        (raw_share_obs_t, pred_velocity_for_shift), dim=-1
                    )
                    critic_input_zero = torch.cat(
                        (raw_share_obs_t, zero_fm), dim=-1
                    )
                else:
                    pred_velocity_shift_expanded = pred_velocity_for_shift.unsqueeze(
                        2
                    ).expand(-1, -1, self.num_agents, -1)
                    zero_fm_expanded = zero_fm.unsqueeze(2).expand(
                        -1, -1, self.num_agents, -1
                    )
                    critic_input_fm = torch.cat(
                        (raw_share_obs_t, pred_velocity_shift_expanded), dim=-1
                    )
                    critic_input_zero = torch.cat(
                        (raw_share_obs_t, zero_fm_expanded), dim=-1
                    )

                critic_input_fm = critic_input_fm.reshape(
                    -1, critic_input_fm.shape[-1]
                )
                critic_input_zero = critic_input_zero.reshape(
                    -1, critic_input_zero.shape[-1]
                )
                value_fm, _ = self.critic.critic(
                    critic_input_fm, rnn_states_t, masks_t
                )
                value_zero, _ = self.critic.critic(
                    critic_input_zero, rnn_states_t, masks_t
                )
                value_delta = value_fm - value_zero
                value_shift = value_delta.abs()
                fm_value_shift_mean = float(value_shift.mean().item())
                fm_value_shift_std = float(value_shift.std(unbiased=False).item())
                fm_value_shift_max = float(value_shift.max().item())
                fm_value_signed_shift_mean = float(value_delta.mean().item())

            print("[FM Critic Sensitivity]")
            print(f"FM grad abs mean: {fm_grad_abs_mean}")
            print(f"FM grad l2 mean: {fm_grad_l2_mean}")
            print(f"FM grad abs max: {fm_grad_abs_max}")
            print(f"FM grad per dim: {fm_grad_per_dim.tolist()}")
            print()
            print(f"FM zero-out value shift mean: {fm_value_shift_mean}")
            print(f"FM zero-out value shift std: {fm_value_shift_std}")
            print(f"FM zero-out value shift max: {fm_value_shift_max}")
            print(
                "FM zero-out signed shift mean: {}".format(
                    fm_value_signed_shift_mean
                )
            )

            self.writter.add_scalar(
                "critic/fm_grad_abs_mean",
                fm_grad_abs_mean,
                total_num_steps,
            )
            self.writter.add_scalar(
                "critic/fm_grad_l2_mean",
                fm_grad_l2_mean,
                total_num_steps,
            )
            self.writter.add_scalar(
                "critic/fm_grad_abs_max",
                fm_grad_abs_max,
                total_num_steps,
            )
            for dim_id, value in enumerate(fm_grad_per_dim):
                self.writter.add_scalar(
                    f"critic/fm_grad_dim_{dim_id}",
                    float(value),
                    total_num_steps,
                )
            self.writter.add_scalar(
                "critic/fm_value_shift_mean",
                fm_value_shift_mean,
                total_num_steps,
            )
            self.writter.add_scalar(
                "critic/fm_value_shift_std",
                fm_value_shift_std,
                total_num_steps,
            )
            self.writter.add_scalar(
                "critic/fm_value_shift_max",
                fm_value_shift_max,
                total_num_steps,
            )
            self.writter.add_scalar(
                "critic/fm_value_signed_shift_mean",
                fm_value_signed_shift_mean,
                total_num_steps,
            )
        finally:
            if critic_was_training:
                self.critic.critic.train()

    def maybe_debug_flow_matching_data(self, fm_train_info=None):
        """Print FM rollout/sample shapes once for debugging."""
        if not self.use_fm:
            return
        self.fm_manager.maybe_debug(
            self.critic_buffer,
            self.get_body_state_debug_info(),
            current_share_obs=self.get_current_share_obs()
            if self.use_fm_critic
            else None,
            fm_train_info=fm_train_info,
        )

    def after_update(self):
        """Do the necessary data operations after an update.
        After an update, copy the data at the last step to the first position of the buffer.
        This will be used for then generating new actions.
        """
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].after_update()
        self.critic_buffer.after_update()

    @torch.no_grad()
    def eval(self):
        """Evaluate the model."""
        self.logger.eval_init()  # logger callback at the beginning of evaluation
        eval_episode = 0

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        while True:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None
                    else None,
                    deterministic=True,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            eval_data = (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            )
            self.logger.eval_per_step(
                eval_data
            )  # logger callback at each step of evaluation

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[
                eval_dones_env == True
            ] = np.zeros(  # if env is done, then reset rnn_state to all zero
                (
                    (eval_dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env == True] = np.zeros(
                ((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
            )

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                return self.logger.eval_log(
                    eval_episode
                )  # logger callback at the end of evaluation

    @torch.no_grad()
    def render(self):
        """Render the model."""
        print("start rendering")
        if self.manual_expand_dims:
            # this env needs manual expansion of the num_of_parallel_envs dimension
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = (
                    np.expand_dims(np.array(eval_available_actions), axis=0)
                    if eval_available_actions is not None
                    else None
                )
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0
                while True:
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
                            eval_obs[:, agent_id],
                            eval_rnn_states[:, agent_id],
                            eval_masks[:, agent_id],
                            eval_available_actions[:, agent_id]
                            if eval_available_actions is not None
                            else None,
                            deterministic=True,
                        )
                        eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                        eval_actions_collector.append(_t2n(eval_actions))
                    eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions[0])
                    rewards += eval_rewards[0][0]
                    eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                    eval_available_actions = (
                        np.expand_dims(np.array(eval_available_actions), axis=0)
                        if eval_available_actions is not None
                        else None
                    )
                    if self.manual_render:
                        self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0]:
                        print(f"total reward of this episode: {rewards}")
                        break
        else:
            # this env does not need manual expansion of the num_of_parallel_envs dimension
            # such as dexhands, which instantiates a parallel env of 64 pair of hands
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0
                while True:
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
                            eval_obs[:, agent_id],
                            eval_rnn_states[:, agent_id],
                            eval_masks[:, agent_id],
                            eval_available_actions[:, agent_id]
                            if eval_available_actions[0] is not None
                            else None,
                            deterministic=True,
                        )
                        eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                        eval_actions_collector.append(_t2n(eval_actions))
                    eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions)
                    rewards += eval_rewards[0][0][0]
                    if self.manual_render:
                        self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0][0]:
                        print(f"total reward of this episode: {rewards}")
                        break
        if "smac" in self.args["env"]:  # replay for smac, no rendering
            if "v2" in self.args["env"]:
                self.envs.env.save_replay()
            else:
                self.envs.save_replay()

    def prep_rollout(self):
        """Prepare for rollout."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_rollout()
        self.critic.prep_rollout()
        self.fm_manager.prep_rollout()

    def prep_training(self):
        """Prepare for training."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_training()
        self.critic.prep_training()
        self.fm_manager.prep_training()

    def save(self):
        """Save model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor = self.actor[agent_id].actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
        policy_critic = self.critic.critic
        torch.save(
            policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + ".pt"
        )
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(self.save_dir) + "/value_normalizer" + ".pt",
            )
        self.fm_manager.save(self.save_dir)

    def restore(self):
        """Restore model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor_state_dict = torch.load(
                str(self.algo_args["train"]["model_dir"])
                + "/actor_agent"
                + str(agent_id)
                + ".pt"
            )
            self.actor[agent_id].actor.load_state_dict(policy_actor_state_dict)
        if not self.algo_args["render"]["use_render"]:
            policy_critic_state_dict = torch.load(
                str(self.algo_args["train"]["model_dir"]) + "/critic_agent" + ".pt"
            )
            self.critic.critic.load_state_dict(policy_critic_state_dict)
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)
            self.fm_manager.restore(self.algo_args["train"]["model_dir"])

    def close(self):
        """Close environment, writter, and logger."""
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if self.algo_args["eval"]["use_eval"] and self.eval_envs is not self.envs:
                self.eval_envs.close()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.logger.close()

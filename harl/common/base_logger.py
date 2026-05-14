"""Base logger."""

import time
import os
import numpy as np


class BaseLogger:
    """Base logger class.
    Used for logging information in the on-policy training pipeline.
    """

    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        """Initialize the logger."""
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self.task_name = self.get_task_name()
        self.num_agents = num_agents
        self.writter = writter
        self.run_dir = run_dir
        self.log_file = open(
            os.path.join(run_dir, "progress.txt"), "w", encoding="utf-8"
        )
        self.latest_eval_episode = None
        self.latest_eval_average_episode_reward = None
        self.latest_eval_max_episode_reward = None
        self.defer_eval_summary_to_episode_log = False
        self.current_train_end_time = None
        self.latest_fm_status = ""
        self.reward_plot_warned = False
        self.reward_history = {
            "step": [],
            "average_step_reward": [],
            "average_episode_reward": [],
            "eval_average_episode_reward": [],
        }

    def get_task_name(self):
        """Get the task name."""
        raise NotImplementedError

    def init(self, episodes):
        """Initialize the logger."""
        self.start = time.time()
        self.episodes = episodes
        self.latest_eval_episode = None
        self.latest_eval_average_episode_reward = None
        self.latest_eval_max_episode_reward = None
        self.defer_eval_summary_to_episode_log = False
        self.current_train_end_time = None
        self.latest_fm_status = ""
        self.reward_history = {
            "step": [],
            "average_step_reward": [],
            "average_episode_reward": [],
            "eval_average_episode_reward": [],
        }
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.train_episode_lengths = np.zeros(
            self.algo_args["train"]["n_rollout_threads"], dtype=np.int32
        )
        self.done_episodes_rewards = []
        self.done_episode_lengths = []
        self.done_count = 0
        self.timeout_done_count = 0
        self.early_termination_done_count = 0
        self.has_timeout_termination_split = False

    def episode_init(self, episode):
        """Initialize the logger for each episode."""
        self.episode = episode

    def per_step(self, data):
        """Process data per step."""
        (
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
        ) = data
        dones_env = np.all(dones, axis=1)
        reward_env = np.mean(rewards, axis=1).flatten()
        self.train_episode_rewards += reward_env
        self.train_episode_lengths += 1
        for t in range(self.algo_args["train"]["n_rollout_threads"]):
            if dones_env[t]:
                self.done_episodes_rewards.append(self.train_episode_rewards[t])
                self.done_episode_lengths.append(self.train_episode_lengths[t])
                self.done_count += 1
                env_info = infos[t][0] if isinstance(infos[t], (list, tuple)) else infos[t]
                if isinstance(env_info, dict) and "bad_transition" in env_info:
                    self.has_timeout_termination_split = True
                    if env_info["bad_transition"]:
                        self.timeout_done_count += 1
                    else:
                        self.early_termination_done_count += 1
                self.train_episode_rewards[t] = 0
                self.train_episode_lengths[t] = 0

    def episode_log(
        self, actor_train_infos, critic_train_info, actor_buffer, critic_buffer
    ):
        """Log information for each episode."""
        self.total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        self.end = self.current_train_end_time or time.time()
        fps = int(self.total_num_steps / (self.end - self.start))

        print("=" * 60)
        print(
            "Env {} | Task {} | Algo {} | Exp {}".format(
                self.args["env"],
                self.task_name,
                self.args["algo"],
                self.args["exp_name"],
            )
        )
        print(
            "Update: {} / {} | Timesteps: {} / {} | FPS: {}".format(
                self.episode,
                self.episodes,
                self.total_num_steps,
                self.algo_args["train"]["num_env_steps"],
                fps,
            )
        )
        print("-" * 60)

        critic_train_info["average_step_rewards"] = critic_buffer.get_mean_rewards()
        critic_train_info["mean_episode_length"] = (
            float(np.mean(self.done_episode_lengths))
            if len(self.done_episode_lengths) > 0
            else 0.0
        )
        critic_train_info["average_episode_rewards"] = (
            float(np.mean(self.done_episodes_rewards))
            if len(self.done_episodes_rewards) > 0
            else 0.0
        )
        if self.has_timeout_termination_split:
            critic_train_info["timeout_done_count"] = float(self.timeout_done_count)
            critic_train_info["early_termination_done_count"] = float(
                self.early_termination_done_count
            )
        critic_train_info["done_count"] = float(self.done_count)
        critic_train_info["termination_rate"] = float(
            self.done_count
            / max(1, self.algo_args["train"]["n_rollout_threads"])
        )
        self.log_train(actor_train_infos, critic_train_info)

        print()
        print("[Reward]")
        print("Average step reward: {}".format(critic_train_info["average_step_rewards"]))
        print(
            "Average episode reward: {}".format(
                critic_train_info["average_episode_rewards"]
            )
        )
        if (
            self.latest_eval_episode == self.episode
            and self.latest_eval_average_episode_reward is not None
        ):
            print(
                "Evaluation average episode reward: {}".format(
                    self.latest_eval_average_episode_reward
                )
            )

        print()
        print("[Episode]")
        print("Mean episode length: {}".format(critic_train_info["mean_episode_length"]))
        print("Done count: {}".format(int(critic_train_info["done_count"])))
        print("Termination rate: {}".format(critic_train_info["termination_rate"]))
        if self.has_timeout_termination_split:
            print(
                "Timeout done count: {}".format(
                    int(critic_train_info["timeout_done_count"])
                )
            )
            print(
                "Early termination done count: {}".format(
                    int(critic_train_info["early_termination_done_count"])
                )
            )

        if self.env_args.get("use_fm", False):
            print()
            print("[Flow Matching]")
            if self.latest_fm_status:
                print("FM status: {}".format(self.latest_fm_status))
            fm_update_triggered = int(critic_train_info.get("fm_update_triggered", 0.0))
            fm_eval_only = int(critic_train_info.get("fm_eval_only", 0.0))
            fm_loss_value = critic_train_info.get("fm_loss", 0.0)
            fm_monitor_error = critic_train_info.get("fm_monitor_error", 0.0)
            per_dim_relative_error_mean = critic_train_info.get(
                "per_dim_relative_error_mean", 0.0
            )
            if fm_update_triggered or fm_eval_only:
                print("FM loss: {}".format(fm_loss_value))
                print(
                    "FM monitor error: {}".format(fm_monitor_error)
                )
                print(
                    "Per-dim relative error mean: {}".format(
                        per_dim_relative_error_mean
                    )
                )
            else:
                print("FM loss: pass")
                print("FM monitor error: pass")
                print("Per-dim relative error mean: pass")
            print("FM num samples: {}".format(int(critic_train_info.get("fm_num_samples", 0))))
            print("FM num updates: {}".format(int(critic_train_info.get("fm_num_updates", 0))))
            print(
                "FM update triggered: {}".format(
                    int(critic_train_info.get("fm_update_triggered", 0.0))
                )
            )
            print(
                "FM update paused: {}".format(
                    int(critic_train_info.get("fm_update_paused", 0.0))
                )
            )
            print(
                "FM feature scale: {}".format(
                    critic_train_info.get("fm_feature_scale", 1.0)
                )
            )
            if self.env_args.get("use_multi_horizon_fm", False):
                print("Multi-horizon FM loss: {}".format(critic_train_info.get("multi_horizon_fm_loss", 0.0)))
                print(
                    "Multi-horizon steps: {}".format(
                        critic_train_info.get("multi_horizon_steps", 0.0)
                    )
                )
            else:
                print("Multi-horizon FM loss: pass")
                print("Multi-horizon steps: pass")
        else:
            print()
            print("[Flow Matching] disabled")

        if self.env_args.get("use_aux_value_heads", False):
            print()
            print("[Auxiliary Value Heads]")
            print("Aux value loss: {}".format(critic_train_info.get("aux_value_loss", 0.0)))
            print(
                "Aux value loss coef: {}".format(
                    critic_train_info.get("aux_value_loss_coef", 0.0)
                )
            )
            print(
                "Valid aux target ratio: {}".format(
                    critic_train_info.get("valid_aux_target_ratio", 0.0)
                )
            )
            print()
            print("[Aux/Main Loss Ratio]")
            print(
                "Raw aux/main loss ratio: {}".format(
                    critic_train_info.get("raw_aux_main_loss_ratio", 0.0)
                )
            )
            print(
                "Weighted aux/main loss ratio: {}".format(
                    critic_train_info.get("weighted_aux_main_loss_ratio", 0.0)
                )
            )
        else:
            print()
            print("[Auxiliary Value Heads] disabled")

        if "fgs_score" in critic_train_info:
            print()
            print("[FGS]")
            print("FGS score: {}".format(critic_train_info["fgs_score"]))
            print(
                "Forward progress: {}".format(
                    critic_train_info.get("fgs_forward_progress", 0.0)
                )
            )
            print(
                "Stability penalty: {}".format(
                    critic_train_info.get("fgs_stability_penalty", 0.0)
                )
            )
            print(
                "Smoothness: {}".format(
                    critic_train_info.get("fgs_smoothness", 0.0)
                )
            )
            print(
                "Weights: alpha={}, beta={}, gamma={}".format(
                    critic_train_info.get("fgs_alpha", 1.0),
                    critic_train_info.get("fgs_beta", 0.1),
                    critic_train_info.get("fgs_gamma", 100.0),
                )
            )
        print("=" * 60)

        self.writter.add_scalar(
            "reward/average_step_reward",
            float(critic_train_info["average_step_rewards"]),
            self.total_num_steps,
        )
        self.writter.add_scalar(
            "reward/average_episode_reward",
            float(critic_train_info["average_episode_rewards"]),
            self.total_num_steps,
        )
        self.writter.add_scalar(
            "reward/mean_episode_length",
            float(critic_train_info["mean_episode_length"]),
            self.total_num_steps,
        )
        if len(self.done_episodes_rewards) > 0:
            self.writter.add_scalars(
                "train_episode_rewards",
                {"aver_rewards": critic_train_info["average_episode_rewards"]},
                self.total_num_steps,
            )
        if hasattr(self.writter, "flush"):
            self.writter.flush()
        self._record_train_reward_metrics(critic_train_info)
        self.done_episodes_rewards = []
        self.done_episode_lengths = []
        self.done_count = 0
        self.timeout_done_count = 0
        self.early_termination_done_count = 0
        self.has_timeout_termination_split = False
        self.latest_eval_episode = None
        self.latest_eval_average_episode_reward = None
        self.latest_eval_max_episode_reward = None
        self.defer_eval_summary_to_episode_log = False
        self.current_train_end_time = None
        self.latest_fm_status = ""

    def eval_init(self):
        """Initialize the logger for evaluation."""
        self.total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        self.eval_episode_rewards = []
        self.one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            self.one_episode_rewards.append([])
            self.eval_episode_rewards.append([])

    def eval_per_step(self, eval_data):
        """Log evaluation information per step."""
        (
            eval_obs,
            eval_share_obs,
            eval_rewards,
            eval_dones,
            eval_infos,
            eval_available_actions,
        ) = eval_data
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            self.one_episode_rewards[eval_i].append(eval_rewards[eval_i])
        self.eval_infos = eval_infos

    def eval_thread_done(self, tid):
        """Log evaluation information."""
        self.eval_episode_rewards[tid].append(
            np.sum(self.one_episode_rewards[tid], axis=0)
        )
        self.one_episode_rewards[tid] = []

    def eval_log(self, eval_episode):
        """Log evaluation information."""
        self.eval_episode_rewards = np.concatenate(
            [rewards for rewards in self.eval_episode_rewards if rewards]
        )
        eval_env_infos = {
            "eval_average_episode_rewards": self.eval_episode_rewards,
            "eval_max_episode_rewards": [np.max(self.eval_episode_rewards)],
        }
        self.log_env(eval_env_infos)
        eval_avg_rew = np.mean(self.eval_episode_rewards)
        eval_max_rew = float(np.max(self.eval_episode_rewards))
        self.latest_eval_episode = self.episode
        self.latest_eval_average_episode_reward = float(eval_avg_rew)
        self.latest_eval_max_episode_reward = eval_max_rew
        self.writter.add_scalar(
            "reward/eval_average_episode_reward",
            float(eval_avg_rew),
            self.total_num_steps,
        )
        self.writter.add_scalar(
            "reward/eval_max_episode_reward",
            eval_max_rew,
            self.total_num_steps,
        )
        if hasattr(self.writter, "flush"):
            self.writter.flush()
        self._record_eval_reward_metrics(float(eval_avg_rew))
        self.log_file.write(
            ",".join(map(str, [self.total_num_steps, eval_avg_rew])) + "\n"
        )
        self.log_file.flush()
        if not self.defer_eval_summary_to_episode_log:
            print("=" * 60)
            print("[Evaluation]")
            print("Average episode reward: {}".format(eval_avg_rew))
            print("Max episode reward: {}".format(eval_max_rew))
            print("=" * 60)
        return float(eval_avg_rew)

    def log_train(self, actor_train_infos, critic_train_info):
        """Log training information."""
        # log actor
        for agent_id in range(self.num_agents):
            for k, v in actor_train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                self.writter.add_scalars(agent_k, {agent_k: v}, self.total_num_steps)
        fm_metric_keys = set()
        if getattr(self, "fm_manager", None) is not None:
            self.fm_manager.log(self, prefix="fm")
            fm_metric_keys = set(self.fm_manager.summarize_fm_info().keys())
        # log critic
        for k, v in critic_train_info.items():
            if isinstance(v, dict) or k in fm_metric_keys:
                continue
            critic_k = "critic/" + k
            if isinstance(v, str):
                if hasattr(self.writter, "add_text"):
                    self.writter.add_text(critic_k, v, self.total_num_steps)
                continue
            self.writter.add_scalars(critic_k, {critic_k: v}, self.total_num_steps)

    def log_env(self, env_infos):
        """Log environment information."""
        for k, v in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalars(k, {k: np.mean(v)}, self.total_num_steps)

    def _record_train_reward_metrics(self, critic_train_info):
        """Append reward metrics and refresh the reward-curve PNG."""
        average_episode_reward = (
            float(critic_train_info["average_episode_rewards"])
            if critic_train_info.get("done_count", 0.0) > 0
            else np.nan
        )
        self.reward_history["step"].append(int(self.total_num_steps))
        self.reward_history["average_step_reward"].append(
            float(critic_train_info["average_step_rewards"])
        )
        self.reward_history["average_episode_reward"].append(average_episode_reward)
        self.reward_history["eval_average_episode_reward"].append(np.nan)
        self._save_reward_curve()

    def _record_eval_reward_metrics(self, eval_avg_rew):
        """Append evaluation reward and refresh the reward-curve PNG."""
        self.reward_history["step"].append(int(self.total_num_steps))
        self.reward_history["average_step_reward"].append(np.nan)
        self.reward_history["average_episode_reward"].append(np.nan)
        self.reward_history["eval_average_episode_reward"].append(float(eval_avg_rew))
        self._save_reward_curve()

    def _smooth_reward_series(self, values, alpha=0.2):
        """EMA smoothing that skips missing values while preserving x positions."""
        smoothed = []
        ema = None
        for value in values:
            if np.isnan(value):
                smoothed.append(np.nan)
                continue
            ema = value if ema is None else alpha * value + (1.0 - alpha) * ema
            smoothed.append(ema)
        return np.asarray(smoothed, dtype=np.float32)

    def _write_reward_curve_csv(self):
        """Write reward history next to the PNG for easy inspection/replotting."""
        csv_path = os.path.join(self.run_dir, "reward_curve.csv")
        with open(csv_path, "w", encoding="utf-8") as out:
            out.write(
                "step,average_step_reward,average_episode_reward,eval_average_episode_reward\n"
            )
            for row_id, step in enumerate(self.reward_history["step"]):
                values = [
                    self.reward_history["average_step_reward"][row_id],
                    self.reward_history["average_episode_reward"][row_id],
                    self.reward_history["eval_average_episode_reward"][row_id],
                ]
                value_text = [
                    "" if np.isnan(value) else "{:.10g}".format(float(value))
                    for value in values
                ]
                out.write(",".join([str(step), *value_text]) + "\n")

    def _save_reward_curve(self):
        """Save a smoothed reward PNG under the current run directory."""
        self._write_reward_curve_csv()
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            if not self.reward_plot_warned:
                print(
                    "Reward PNG output skipped because matplotlib is unavailable: {}".format(
                        exc
                    )
                )
                self.reward_plot_warned = True
            return

        steps = np.asarray(self.reward_history["step"], dtype=np.int64)
        fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=140)
        values = np.asarray(
            self.reward_history["average_episode_reward"], dtype=np.float32
        )
        valid = ~np.isnan(values)
        if np.any(valid):
            ax.plot(
                steps[valid],
                values[valid],
                color="#2ca02c",
                alpha=0.28,
                linewidth=1.0,
                label="Average episode reward",
            )
            smoothed = self._smooth_reward_series(values)
            smooth_valid = ~np.isnan(smoothed)
            ax.plot(
                steps[smooth_valid],
                smoothed[smooth_valid],
                color="#2ca02c",
                linewidth=2.2,
                label="Average episode reward smoothed",
            )

        ax.set_title(
            "{} | {} | {} average episode reward".format(
                self.args["algo"], self.task_name, self.args["exp_name"]
            )
        )
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Average Episode Return")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(self.run_dir, "reward_curve.png"))
        plt.close(fig)

    def close(self):
        """Close the logger."""
        self.log_file.close()

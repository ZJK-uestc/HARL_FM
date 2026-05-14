#!/usr/bin/env bash
set -euo pipefail

# Run HAPPO+FM for five seeds with the same non-FM settings as the baseline.
SCENARIO="${SCENARIO:-Ant-v2}"
AGENT_CONF="${AGENT_CONF:-4x2}"
NUM_ENV_STEPS="${NUM_ENV_STEPS:-15000000}"
SEEDS=(1 2 3 4 42)

COMMON_ARGS=(
  --algo happo
  --env mamujoco
  --scenario "${SCENARIO}"
  --agent_conf "${AGENT_CONF}"
  --num_env_steps "${NUM_ENV_STEPS}"
  --use_fm True
  --train_fm True
  --use_fm_critic True
  --fm_update_interval 25
  --fm_feature_scale 0.1
  --fm_horizon 10
  --use_multi_horizon_fm True
  --use_fm_target_normalization True
  --use_aux_value_heads True
  --use_horizon_loss_weight True
)

for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  seed_id=$((index + 1))
  # Run one HAPPO+FM seed.
  python examples/train.py "${COMMON_ARGS[@]}" \
    --seed "${seed}" \
    --exp_name "happo_fm_${NUM_ENV_STEPS}_seed${seed_id}"
done

#!/usr/bin/env bash
set -euo pipefail

# Run HAPPO baseline for five seeds.
SCENARIO="${SCENARIO:-Ant-v2}"
AGENT_CONF="${AGENT_CONF:-6x1}"
NUM_ENV_STEPS="${NUM_ENV_STEPS:-15000000}"
SEEDS=(1 2 3 4 42)

COMMON_ARGS=(
  --algo happo
  --env mamujoco
  --scenario "${SCENARIO}"
  --agent_conf "${AGENT_CONF}"
  --num_env_steps "${NUM_ENV_STEPS}"
  --use_fm False
  --train_fm False
  --use_fm_critic False
  --use_aux_value_heads False
)

for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[$index]}"
  seed_id=$((index + 1))
  # Run one HAPPO baseline seed.
  python examples/train.py "${COMMON_ARGS[@]}" \
    --seed "${seed}" \
    --exp_name "happo_${NUM_ENV_STEPS}_seed${seed_id}"
done

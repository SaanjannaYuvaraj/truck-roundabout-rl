#!/usr/bin/env bash
# Full experiment: 3 vehicle types x 3 seeds, then evaluation and plots.
# Run on EC2 in the background:
#   nohup bash run_all.sh > logs/run_all.log 2>&1 &
#   tail -f logs/run_all.log
set -e
mkdir -p logs results
TIMESTEPS=${TIMESTEPS:-60000}

for VEH in car rigid truck; do
  for SEED in 0 1 2; do
    echo "=== train $VEH seed $SEED ($(date)) ==="
    python train_ppo.py --vehicle $VEH --seed $SEED --timesteps $TIMESTEPS > logs/train_${VEH}_seed${SEED}.log 2>&1
  done
  echo "=== evaluate $VEH ($(date)) ==="
  python evaluate.py --vehicle $VEH --seeds 0 1 2 --episodes 100 > logs/eval_${VEH}.log 2>&1
done

python plot_results.py
python trailer_kinematics.py
echo "ALL DONE $(date)"

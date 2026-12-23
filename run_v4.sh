#!/usr/bin/env bash
# V4: train 5 PPO seeds for ONE vehicle and ONE crash penalty, then evaluate on 300 episodes.
# Run one job per (vehicle, penalty) - e.g. one per EC2 instance - with nohup:
#   nohup bash run_v4.sh truck -3 > logs/v4_truck_p3.log 2>&1 &
set -e
VEH=${1:?vehicle: car or truck}
PEN=${2:?penalty: -1 -2 -3 -4 -5}
DURATION=${DURATION:-20}        # set the value chosen with check_geometry.py
TIMESTEPS=${TIMESTEPS:-100000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
mkdir -p logs results_v4
P=${PEN#-}
for S in $SEEDS; do
  echo "=== train $VEH penalty $PEN seed $S ($(date)) ==="
  python train_ppo.py --vehicle "$VEH" --seed "$S" --timesteps "$TIMESTEPS" \
         --collision_reward "$PEN" --duration "$DURATION" > "logs/train_${VEH}_p${P}_seed${S}.log" 2>&1
done
EXTRA=""
if [ "$PEN" = "-1" ]; then EXTRA="--with_baselines"; fi
echo "=== evaluate $VEH penalty $PEN ($(date)) ==="
python evaluate_v4.py --vehicle "$VEH" --penalty "$PEN" --seeds $SEEDS --episodes 300 \
       --duration "$DURATION" $EXTRA > "logs/eval_${VEH}_p${P}.log" 2>&1
echo "DONE $VEH $PEN $(date)"

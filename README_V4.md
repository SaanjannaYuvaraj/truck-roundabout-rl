# V4 experiments: truck-roundabout-rl

V4 strengthens the V3 results for the book chapter:

| Area | V3 | V4 |
|---|---|---|
| Training | 20k steps | 100k steps (`TIMESTEPS`) |
| Seeds | 3 | 5 |
| Evaluation episodes | 100 | 300 (same seeds for every policy, so the comparison is paired) |
| Collision penalties | −1, −5 | −1, −2, −3, −4, −5 |
| Baseline | Original gap acceptance | Original + tuned (tuned on separate episodes, seeds 20000+) |
| Successful exit | – | `exited`: entered the ring and left through an exit without crashing |
| Freezing | Mean speed only | `stopped_frac` and `frozen` (no crash, no exit, stopped ≥ 50% of the episode) |
| Training curves | – | From the SB3 monitor files |
| Statistics | Mean ± std | Mean ± std over seeds + 95% Wilson CIs for rates |

## New and changed files

- `v4_common.py`: shared metrics (exit, timeout, freezing), seed offsets and the Wilson CI
- `check_geometry.py`: quick check of the ring geometry and the episode length (**run first**)
- `tune_baseline.py`: grid search of the gap-acceptance parameters on tuning episodes
- `evaluate_v4.py`: evaluates PPO for any penalty and seed set, and optionally both baselines
- `analyse_v4.py`: summary table, penalty-sweep figure, training-curve figure
- `run_v4.sh`: one job = one vehicle × one penalty (trains 5 seeds, then evaluates)
- `train_ppo.py` (changed): adds `--duration`, default 100k steps

Copy all of these into the repo folder, replacing `train_ppo.py`.

## Steps

**0. Set up each machine (EC2 or Mac).**
```bash
cd truck-roundabout-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p logs results_v4
```

**1. Check the geometry and the episode length (about a minute each).**
```bash
python check_geometry.py --vehicle truck --duration 20
python check_geometry.py --vehicle car   --duration 20
```
The closest approach should be about 20 m (the ring radius). If the truck times out often, try
`--duration 30` and use that value for **every** step below (`DURATION=30`).

**2. Time one short run** to estimate how long the full job takes (multiply by 20 for 100k steps):
```bash
time python train_ppo.py --vehicle truck --seed 99 --timesteps 5000 --duration 20
```

**3. Tune the baselines (once per vehicle).**
```bash
nohup python tune_baseline.py --vehicle truck --duration 20 > logs/tune_truck.log 2>&1 &
nohup python tune_baseline.py --vehicle car   --duration 20 > logs/tune_car.log 2>&1 &
```
This writes `results_v4/tuned_baseline_<vehicle>.json`. Copy that file to whichever machines run the `-1` jobs.

**4. Run the 10 jobs: one per (vehicle, penalty).** On 10 EC2 instances, run one job per instance:
```bash
DURATION=20 nohup bash run_v4.sh truck -1 > logs/v4_truck_p1.log 2>&1 &
DURATION=20 nohup bash run_v4.sh truck -2 > logs/v4_truck_p2.log 2>&1 &
DURATION=20 nohup bash run_v4.sh truck -3 > logs/v4_truck_p3.log 2>&1 &
DURATION=20 nohup bash run_v4.sh truck -4 > logs/v4_truck_p4.log 2>&1 &
DURATION=20 nohup bash run_v4.sh truck -5 > logs/v4_truck_p5.log 2>&1 &
DURATION=20 nohup bash run_v4.sh car -1   > logs/v4_car_p1.log 2>&1 &
DURATION=20 nohup bash run_v4.sh car -2   > logs/v4_car_p2.log 2>&1 &
DURATION=20 nohup bash run_v4.sh car -3   > logs/v4_car_p3.log 2>&1 &
DURATION=20 nohup bash run_v4.sh car -4   > logs/v4_car_p4.log 2>&1 &
DURATION=20 nohup bash run_v4.sh car -5   > logs/v4_car_p5.log 2>&1 &
```
Check progress with `tail -f logs/v4_truck_p1.log`. On a Mac, put `caffeinate -i` after `nohup`.

**5. Collect and analyse.** Copy every machine's `runs/` and `results_v4/` folders into one place, then:
```bash
python analyse_v4.py
```
Outputs: `results_v4/summary_v4.csv`, `results_v4/fig_penalty_sweep.png`, `results_v4/fig_training_curves.png`.

## Notes
- The tuned baseline is chosen by *exit rate − 2 × collision rate* on 50 tuning episodes per setting. State this in the chapter.
- "Exited" is measured geometrically (entered within 6 m of the ring, later more than 25 m beyond it), so it does not depend on highway-env internals. Check that `check_geometry.py` gives sensible numbers first.
- The truck in traffic is still a rigid long-vehicle proxy. V4 does not change the vehicle model.

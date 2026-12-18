# Autonomous Truck Behaviour at Roundabouts: Learned vs Rule-Based Driving

A small multi-agent simulation study of how an autonomous heavy goods vehicle should behave at a busy# Autonomous Truck Behaviour at Roundabouts: Learned vs Rule-Based Driving

A small multi-agent simulation study of how an autonomous heavy goods vehicle should behave at a busy
roundabout. A **PPO reinforcement-learning driver** is compared with a **rule-based gap-acceptance driver**
for a 16.5 m truck and a 5 m car, followed by a **reward-sensitivity study** and a **kinematic
tractor–trailer model** that shows why articulated vehicles need different behaviour.

**Key findings (3 training seeds × 100 unseen evaluation episodes per policy)**

- **Truck:** the learned policy was **about 30% faster** than the gap-acceptance baseline (6.0 vs 4.7 m/s)
  with slightly fewer collisions (12.3% vs 14%), consistent across seeds.
- **Reward sensitivity is vehicle-specific:** a stronger collision penalty (−5) cut car collisions by about
  70% (18.7% → 5.7%) but made the truck **freeze** (0% collisions at 0.3 m/s), a classic
  over-conservative "freezing robot" failure.
- **Trailer off-tracking:** at a 15 m radius roundabout the trailer cuts about **2.0 m** inside the tractor's
  path, against about 0.2 m for a car, so a truck needs a wider swept path.

---

## 1. What is modelled

| Part | What it models | File |
|---|---|---|
| Multi-agent simulation | Ego vehicle + rule-driven traffic (IDM/MOBIL) at a roundabout, built on highway-env `roundabout-v0` | `truck_env.py` |
| Vehicle types | Car (5 m, up to 16 m/s) and truck (16.5 m × 2.55 m, up to 8 m/s) | `truck_env.py` |
| Rule-based behaviour | Gap acceptance: safe gap = 12 m + vehicle length + 2 s × speed | `baseline_gap_acceptance.py` |
| Learned behaviour | PPO (Stable-Baselines3), 4 parallel environments, 20k steps, 3 seeds per setting | `train_ppo.py` |
| Evaluation | 100 unseen episodes per policy; collision rate, mean speed, closest body-to-body gap | `evaluate.py` |
| Reward sensitivity | Collision penalty −1 (default) vs −5 | `train_ppo.py --collision_reward`, `plot_reward_sensitivity.py` |
| Articulated vehicle | Kinematic tractor–trailer model: swept path, off-tracking, hitch angle | `trailer_kinematics.py` |

## 2. Results

### 2.1 Learned vs rule-based driving

All policies are scored in the same environment. PPO values are mean ± std over 3 seeds; the rule is deterministic.

| Vehicle | Driver | Collision rate ↓ | Mean speed (m/s) ↑ | Closest gap (m) |
|---|---|---|---|---|
| Car | Gap-acceptance rule | **0%** | 9.6 | 7.3 |
| Car | PPO, penalty −1 | 18.7% ± 6.4 | **11.0** ± 0.4 | 5.0 ± 0.2 |
| Car | PPO, penalty −5 | 5.7% ± 2.3 | 8.1 ± 1.5 | 5.2 ± 0.8 |
| Truck | Gap-acceptance rule | 14% | 4.7 | 3.2 |
| Truck | PPO, penalty −1 | **12.3%** ± 1.5 | **6.0** ± 0.2 | 2.8 ± 0.3 |
| Truck | PPO, penalty −5 | 0% | 0.3 ± 0.02 (frozen) | 2.6 |

![Learned vs rule-based](comparison.png)

### 2.2 Reward sensitivity

![Reward sensitivity](reward_sensitivity.png)

**Interpretation**

1. **The truck benefits most from learning.** A hand-written rule for a long, slow vehicle is
   over-cautious (slow) yet still collides 14% of the time. PPO found a better balance of progress and safety.
2. **The car case is easy for rules.** A short, fast car at a roundabout is handled perfectly by simple
   gap acceptance, while PPO with the default reward learned risky, speed-seeking behaviour.
3. **The right safety–efficiency trade-off depends on the vehicle.** The same stronger penalty that made the
   car much safer made the truck stop altogether. Behaviour models and rewards for articulated vehicles
   need vehicle-specific design and evaluation; they cannot simply be carried over from cars.

### 2.3 Articulated tractor–trailer swept path

| Roundabout radius | Trailer off-tracking | Car off-tracking | Max hitch angle |
|---|---|---|---|
| 15 m | 2.03 m | 0.24 m | 28.7° |
| 20 m | 1.48 m | 0.18 m | 21.2° |
| 25 m | 1.17 m | 0.14 m | 16.8° |
| 30 m | 0.97 m | 0.12 m | 13.9° |

![Swept path](trailer_swept_path.png)

## 3. Limitations

- In the traffic simulation the truck is a **rigid long-vehicle proxy**; the articulation is modelled
  separately in `trailer_kinematics.py` and not yet coupled into traffic.
- Other road users follow highway-env's IDM/MOBIL rules, not behaviour learned from real data.
- Discrete high-level actions (faster / slower / idle), single roundabout geometry, no sensor noise,
  pedestrians or cyclists.
- Short training (20k steps per model) and only two penalty values; results are indicative, not final.

## 4. Next steps

1. Couple the tractor–trailer kinematics into the simulator so collisions use the true swept path.
2. Move to SUMO or CARLA / CommonRoad with real UK roundabout geometry (OpenStreetMap), including
   truck–trailer vehicle classes.
3. Learn other road users' behaviour from real trajectory data (e.g. the rounD roundabout dataset) with
   imitation learning or trajectory prediction, so digital-twin agents behave like real drivers.
4. Tune the safety–efficiency trade-off per vehicle (intermediate penalties, constrained RL) and train longer.
5. Multi-agent RL for several autonomous trucks between port and logistics hub.

## 5. How to reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python trailer_kinematics.py                                          # swept-path figure
python train_ppo.py --vehicle truck --seed 0 --timesteps 20000        # one PPO model
python train_ppo.py --vehicle truck --seed 0 --timesteps 20000 --collision_reward -5
python evaluate.py --vehicle truck --seeds 0 1 2 --episodes 100       # vs gap-acceptance baseline
python plot_results.py && python plot_reward_sensitivity.py
```

Long runs in the background (macOS, keeps the machine awake):

```bash
nohup caffeinate -i bash run_all.sh > logs/run_all.log 2>&1 &
```

## 6. Link to my PhD research

My PhD (TL-PPO, TR-DP-AFRL, AutoFedInt) develops PPO-based decision-making for heterogeneous agents under
changing conditions in edge–cloud federated learning, with multi-seed evaluation, baselines, ablations and
reward-sensitivity analysis, and simulation-first development followed by deployment on a real AWS testbed.
This project applies the same methods to heterogeneous road vehicles.

roundabout. A **PPO reinforcement-learning driver** is compared with a **rule-based gap-acceptance driver**
for a 16.5 m truck and a 5 m car, followed by a **reward-sensitivity study** and a **kinematic
tractor–trailer model** that shows why articulated vehicles need different behaviour.

**Key findings (3 training seeds × 100 unseen evaluation episodes per policy)**

- **Truck:** the learned policy was **about 30% faster** than the gap-acceptance baseline (6.0 vs 4.7 m/s)
  with slightly fewer collisions (12.3% vs 14%), consistent across seeds.
- **Reward sensitivity is vehicle-specific:** a stronger collision penalty (−5) cut car collisions by about
  70% (18.7% → 5.7%) but made the truck **freeze** (0% collisions at 0.3 m/s), a classic
  over-conservative "freezing robot" failure.
- **Trailer off-tracking:** at a 15 m radius roundabout the trailer cuts about **2.0 m** inside the tractor's
  path, against about 0.2 m for a car, so a truck needs a wider swept path.

---

## 1. What is modelled

| Part | What it models | File |
|---|---|---|
| Multi-agent simulation | Ego vehicle + rule-driven traffic (IDM/MOBIL) at a roundabout, built on highway-env `roundabout-v0` | `truck_env.py` |
| Vehicle types | Car (5 m, up to 16 m/s) and truck (16.5 m × 2.55 m, up to 8 m/s) | `truck_env.py` |
| Rule-based behaviour | Gap acceptance: safe gap = 12 m + vehicle length + 2 s × speed | `baseline_gap_acceptance.py` |
| Learned behaviour | PPO (Stable-Baselines3), 4 parallel environments, 20k steps, 3 seeds per setting | `train_ppo.py` |
| Evaluation | 100 unseen episodes per policy; collision rate, mean speed, closest body-to-body gap | `evaluate.py` |
| Reward sensitivity | Collision penalty −1 (default) vs −5 | `train_ppo.py --collision_reward`, `plot_reward_sensitivity.py` |
| Articulated vehicle | Kinematic tractor–trailer model: swept path, off-tracking, hitch angle | `trailer_kinematics.py` |

## 2. Results

### 2.1 Learned vs rule-based driving

All policies are scored in the same environment. PPO values are mean ± std over 3 seeds; the rule is deterministic.

| Vehicle | Driver | Collision rate ↓ | Mean speed (m/s) ↑ | Closest gap (m) |
|---|---|---|---|---|
| Car | Gap-acceptance rule | **0%** | 9.6 | 7.3 |
| Car | PPO, penalty −1 | 18.7% ± 6.4 | **11.0** ± 0.4 | 5.0 ± 0.2 |
| Car | PPO, penalty −5 | 5.7% ± 2.3 | 8.1 ± 1.5 | 5.2 ± 0.8 |
| Truck | Gap-acceptance rule | 14% | 4.7 | 3.2 |
| Truck | PPO, penalty −1 | **12.3%** ± 1.5 | **6.0** ± 0.2 | 2.8 ± 0.3 |
| Truck | PPO, penalty −5 | 0% | 0.3 ± 0.02 (frozen) | 2.6 |

![Learned vs rule-based](results/comparison.png)

### 2.2 Reward sensitivity

![Reward sensitivity](results/reward_sensitivity.png)

**Interpretation**

1. **The truck benefits most from learning.** A hand-written rule for a long, slow vehicle is
   over-cautious (slow) yet still collides 14% of the time. PPO found a better balance of progress and safety.
2. **The car case is easy for rules.** A short, fast car at a roundabout is handled perfectly by simple
   gap acceptance, while PPO with the default reward learned risky, speed-seeking behaviour.
3. **The right safety–efficiency trade-off depends on the vehicle.** The same stronger penalty that made the
   car much safer made the truck stop altogether. Behaviour models and rewards for articulated vehicles
   need vehicle-specific design and evaluation; they cannot simply be carried over from cars.

### 2.3 Articulated tractor–trailer swept path

| Roundabout radius | Trailer off-tracking | Car off-tracking | Max hitch angle |
|---|---|---|---|
| 15 m | 2.03 m | 0.24 m | 28.7° |
| 20 m | 1.48 m | 0.18 m | 21.2° |
| 25 m | 1.17 m | 0.14 m | 16.8° |
| 30 m | 0.97 m | 0.12 m | 13.9° |

![Swept path](results/trailer_swept_path.png)

## 3. Limitations

- In the traffic simulation the truck is a **rigid long-vehicle proxy**; the articulation is modelled
  separately in `trailer_kinematics.py` and not yet coupled into traffic.
- Other road users follow highway-env's IDM/MOBIL rules, not behaviour learned from real data.
- Discrete high-level actions (faster / slower / idle), single roundabout geometry, no sensor noise,
  pedestrians or cyclists.
- Short training (20k steps per model) and only two penalty values; results are indicative, not final.

## 4. Next steps

1. Couple the tractor–trailer kinematics into the simulator so collisions use the true swept path.
2. Move to SUMO or CARLA / CommonRoad with real UK roundabout geometry (OpenStreetMap), including
   truck–trailer vehicle classes.
3. Learn other road users' behaviour from real trajectory data (e.g. the rounD roundabout dataset) with
   imitation learning or trajectory prediction, so digital-twin agents behave like real drivers.
4. Tune the safety–efficiency trade-off per vehicle (intermediate penalties, constrained RL) and train longer.
5. Multi-agent RL for several autonomous trucks between port and logistics hub.

## 5. How to reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python trailer_kinematics.py                                          # swept-path figure
python train_ppo.py --vehicle truck --seed 0 --timesteps 20000        # one PPO model
python train_ppo.py --vehicle truck --seed 0 --timesteps 20000 --collision_reward -5
python evaluate.py --vehicle truck --seeds 0 1 2 --episodes 100       # vs gap-acceptance baseline
python plot_results.py && python plot_reward_sensitivity.py
```

Long runs in the background (macOS, keeps the machine awake):

```bash
nohup caffeinate -i bash run_all.sh > logs/run_all.log 2>&1 &
```

## 6. Link to my PhD research

My PhD (TL-PPO, TR-DP-AFRL, AutoFedInt) develops PPO-based decision-making for heterogeneous agents under
changing conditions in edge–cloud federated learning, with multi-seed evaluation, baselines, ablations and
reward-sensitivity analysis, and simulation-first development followed by deployment on a real AWS testbed.
This project applies the same methods to heterogeneous road vehicles.

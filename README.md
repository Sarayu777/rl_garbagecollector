# RL Garbage Collection Route Optimization

## Problem Statement
A garbage truck must collect waste from bins placed across a 5x5 city grid and return to the depot. The goal is to learn the most efficient collection route using Reinforcement Learning to minimize travel distance and waiting time.

## SDG Mapping
- **SDG 11** – Sustainable Cities and Communities
- **SDG 12** – Responsible Consumption and Production

## Algorithm
**Q-Learning** — chosen because the state space (truck position + bin statuses + capacity) is discrete and small enough for a tabular Q-table. Q-learning is off-policy, meaning it learns the globally optimal policy regardless of exploration moves.

## State, Action, Reward
| Component | Definition |
|-----------|-----------|
| State | (truck_row, truck_col, bin_statuses, capacity) |
| Action | move_N, move_S, move_E, move_W, collect, return |
| Reward | +10 collect bin, -1 per move, -3 invalid, +20 complete |

## Project Structure
rl_garbagecollector/
├── simulate.py              # Environment
├── train.py                 # Q-Learning training
├── baseline.py              # Fixed-timer baseline
├── plot_results.py          # Generate plots
├── config/
│   ├── qlearning_v1.yaml    # Run 1 config
│   └── qlearning_v2.yaml    # Run 2 config
├── results/                 # CSV logs per run
├── policies/                # Saved Q-table policies
└── plots/                   # Generated graphs
## How to Reproduce

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/rl_garbagecollector.git
cd rl_garbagecollector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run experiment 1
```bash
python train.py --config config/qlearning_v1.yaml
```

### 4. Run experiment 2
```bash
python train.py --config config/qlearning_v2.yaml
```

### 5. Run baseline
```bash
python baseline.py
```

### 6. Generate plots
```bash
python plot_results.py
```

## Results

| Metric | Baseline (Fixed) | RL Policy (Run 1) |
|--------|-----------------|-------------------|
| Avg Reward | -50.00 | 99.10 |
| Avg Waiting Time | 16.00 | lower |

## Monitoring Plan
If deployed in a real-world scenario, we would monitor:
- Average bin waiting time per collection cycle
- Number of overflowing bins per day
- Truck fuel consumption per route
- Collection completion rate per episode
- Policy drift — if reward drops significantly, trigger retraining

## Convergence Analysis
- Run 1 (100 episodes): Reward improved from -58.9 to 99.1
- Run 2 (200 episodes): Slower epsilon decay allows deeper exploration
- Both runs show clear convergence as epsilon approaches minimum

## References
- Sutton & Barto, Reinforcement Learning: An Introduction
- OpenAI Gym Documentation
- Q-Learning: Watkins & Dayan, 1992
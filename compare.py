import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('plots', exist_ok=True)

# Load results
run1 = pd.read_csv('results/results_1.csv')
run2 = pd.read_csv('results/results_2.csv')
baseline = pd.read_csv('results/baseline_results.csv')

# --- Comparison Table ---
print("=" * 55)
print("       BASELINE vs RL POLICY COMPARISON TABLE")
print("=" * 55)
print(f"{'Metric':<30} {'Baseline':>10} {'RL Run1':>10}")
print("-" * 55)
print(f"{'Avg Reward':<30} {baseline['total_reward'].mean():>10.2f} {run1['total_reward'].mean():>10.2f}")
print(f"{'Avg Waiting Time':<30} {baseline['waiting_time'].mean():>10.2f} {run1['waiting_time'].mean():>10.2f}")
print(f"{'Avg Bins Collected':<30} {baseline['bins_collected'].mean():>10.2f} {run1['bins_collected'].mean():>10.2f}")
print(f"{'Best Episode Reward':<30} {baseline['total_reward'].max():>10.2f} {run1['total_reward'].max():>10.2f}")
print(f"{'Worst Episode Reward':<30} {baseline['total_reward'].min():>10.2f} {run1['total_reward'].min():>10.2f}")
print("=" * 55)

# --- Plot 1: Baseline vs RL Reward ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(run1['episode'],
        run1['total_reward'].rolling(10).mean(),
        label='RL Policy (Run 1)',
        color='#378ADD', linewidth=2)

ax.plot(run2['episode'],
        run2['total_reward'].rolling(10).mean(),
        label='RL Policy (Run 2)',
        color='#639922', linewidth=2)

ax.axhline(y=baseline['total_reward'].mean(),
           color='#E24B4A', linestyle='--',
           linewidth=2, label='Baseline (Fixed Timer)')

ax.fill_between(run1['episode'],
                run1['total_reward'].rolling(10).mean(),
                baseline['total_reward'].mean(),
                alpha=0.1, color='#378ADD')

ax.set_title('Baseline vs RL Policy — Reward Comparison', fontsize=14)
ax.set_xlabel('Episode')
ax.set_ylabel('Total Reward (rolling avg 10)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/baseline_vs_rl.png', dpi=150)
plt.close()
print("\nSaved: plots/baseline_vs_rl.png")

# --- Plot 2: Waiting Time Comparison ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(run1['episode'],
        run1['waiting_time'].rolling(10).mean(),
        label='RL Policy (Run 1)',
        color='#378ADD', linewidth=2)

ax.axhline(y=baseline['waiting_time'].mean(),
           color='#E24B4A', linestyle='--',
           linewidth=2, label='Baseline (Fixed Timer)')

ax.set_title('Baseline vs RL Policy — Waiting Time', fontsize=14)
ax.set_xlabel('Episode')
ax.set_ylabel('Waiting Time (rolling avg 10)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/waiting_time_comparison.png', dpi=150)
plt.close()
print("Saved: plots/waiting_time_comparison.png")

# --- Analysis ---
print("\n" + "=" * 55)
print("                  ANALYSIS")
print("=" * 55)
rl_avg = run1['total_reward'].mean()
base_avg = baseline['total_reward'].mean()
improvement = ((rl_avg - base_avg) / abs(base_avg)) * 100
print(f"RL improved reward by {improvement:.1f}% over baseline.")
print(f"RL performs better when epsilon is low (exploitation).")
print(f"RL performs badly in early episodes (high exploration).")
print(f"Baseline is consistent but never improves over time.")
print("=" * 55)
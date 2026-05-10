import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs('plots', exist_ok=True)

# Load data
run1 = pd.read_csv('results/results_1.csv')
run2 = pd.read_csv('results/results_2.csv')
baseline = pd.read_csv('results/baseline_results.csv')

# --- Plot 1: Average Reward over Episodes ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(run1['episode'], run1['total_reward'].rolling(10).mean(),
        label='RL Run 1 (100 eps)', color='#378ADD', linewidth=2)
ax.plot(run2['episode'], run2['total_reward'].rolling(10).mean(),
        label='RL Run 2 (200 eps)', color='#639922', linewidth=2)
ax.axhline(y=baseline['total_reward'].mean(), color='#E24B4A',
           linestyle='--', linewidth=2, label='Baseline (Fixed)')

ax.set_title('Average Reward over Episodes', fontsize=14)
ax.set_xlabel('Episode')
ax.set_ylabel('Reward (rolling avg 10)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/reward_over_episodes.png', dpi=150)
plt.close()
print("Saved: plots/reward_over_episodes.png")

# --- Plot 2: Waiting Time over Episodes ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(run1['episode'], run1['waiting_time'].rolling(10).mean(),
        label='RL Run 1', color='#378ADD', linewidth=2)
ax.plot(run2['episode'], run2['waiting_time'].rolling(10).mean(),
        label='RL Run 2', color='#639922', linewidth=2)
ax.axhline(y=baseline['waiting_time'].mean(), color='#E24B4A',
           linestyle='--', linewidth=2, label='Baseline (Fixed)')

ax.set_title('Waiting Time over Episodes', fontsize=14)
ax.set_xlabel('Episode')
ax.set_ylabel('Waiting Time (rolling avg 10)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/waiting_time_over_episodes.png', dpi=150)
plt.close()
print("Saved: plots/waiting_time_over_episodes.png")

# --- Plot 3: Epsilon Decay ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(run1['episode'], run1['epsilon'],
        label='Run 1 epsilon', color='#BA7517', linewidth=2)
ax.plot(run2['episode'], run2['epsilon'],
        label='Run 2 epsilon', color='#993556', linewidth=2)

ax.set_title('Epsilon Decay over Episodes', fontsize=14)
ax.set_xlabel('Episode')
ax.set_ylabel('Epsilon')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/epsilon_decay.png', dpi=150)
plt.close()
print("Saved: plots/epsilon_decay.png")

print("\nAll plots saved to plots/ folder!")
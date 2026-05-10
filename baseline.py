import numpy as np
import csv
import os
from simulate import GarbageEnv

def run_baseline(episodes=100):
    env = GarbageEnv()
    os.makedirs('results', exist_ok=True)

    total_rewards = []
    total_waiting = []

    with open('results/baseline_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'episode', 'total_reward',
            'bins_collected', 'waiting_time'
        ])

        for ep in range(1, episodes + 1):
            state = env.reset()
            done = False
            ep_reward = 0
            step = 0

            while not done:
                # Fixed timer strategy: cycle through actions in order
                action = step % len(env.actions)
                state, reward, done = env.step(action)
                ep_reward += reward
                step += 1

            waiting_time = env.get_waiting_time()
            total_rewards.append(ep_reward)
            total_waiting.append(waiting_time)

            writer.writerow([
                ep, round(ep_reward, 2),
                env.bins_collected, waiting_time
            ])

            if ep % 10 == 0:
                print(f"Baseline Episode {ep}/{episodes} | "
                      f"Reward: {ep_reward:.1f} | "
                      f"Waiting Time: {waiting_time:.1f}")

    avg_reward = np.mean(total_rewards)
    avg_waiting = np.mean(total_waiting)

    print(f"\nBaseline complete.")
    print(f"Avg Reward:       {avg_reward:.2f}")
    print(f"Avg Waiting Time: {avg_waiting:.2f}")
    print(f"Results saved to: results/baseline_results.csv")

    return avg_reward, avg_waiting

if __name__ == '__main__':
    run_baseline()
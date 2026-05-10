import numpy as np
import pickle
import csv
import yaml
import argparse
import os
from simulate import GarbageEnv

def get_q(Q, state, action):
    return Q.get((state, action), 0.0)

def best_action(Q, state, num_actions):
    vals = [get_q(Q, state, a) for a in range(num_actions)]
    return int(np.argmax(vals))

def max_q(Q, state, num_actions):
    return max([get_q(Q, state, a) for a in range(num_actions)])

def train(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    run_id = config['run_id']
    episodes = config['episodes']
    alpha = config['alpha']
    gamma = config['gamma']
    epsilon = config['epsilon_start']
    epsilon_end = config['epsilon_end']
    epsilon_decay = config['epsilon_decay']
    policy_path = config['policy_save_path']
    results_path = config['results_save_path']

    env = GarbageEnv()
    num_actions = len(env.actions)
    Q = {}

    os.makedirs('results', exist_ok=True)
    os.makedirs('policies', exist_ok=True)

    reward_history = []

    with open(results_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'run_id', 'episode', 'total_reward',
            'bins_collected', 'waiting_time',
            'epsilon', 'alpha', 'gamma'
        ])

        for ep in range(1, episodes + 1):
            state = env.reset()
            done = False
            ep_reward = 0

            while not done:
                if np.random.rand() < epsilon:
                    action = np.random.randint(num_actions)
                else:
                    action = best_action(Q, state, num_actions)

                next_state, reward, done = env.step(action)

                old_q = get_q(Q, state, action)
                new_q = old_q + alpha * (
                    reward + gamma * max_q(Q, next_state, num_actions) - old_q
                )
                Q[(state, action)] = new_q

                state = next_state
                ep_reward += reward

            epsilon = max(epsilon_end, epsilon * epsilon_decay)
            reward_history.append(ep_reward)
            avg_reward = np.mean(reward_history[-10:])
            waiting_time = env.get_waiting_time()

            writer.writerow([
                run_id, ep, round(ep_reward, 2),
                env.bins_collected, waiting_time,
                round(epsilon, 4), alpha, gamma
            ])

            if ep % 10 == 0:
                print(f"Episode {ep}/{episodes} | "
                      f"Reward: {ep_reward:.1f} | "
                      f"Avg(10): {avg_reward:.1f} | "
                      f"Epsilon: {epsilon:.3f} | "
                      f"Bins: {env.bins_collected}")

    with open(policy_path, 'wb') as f:
        pickle.dump(Q, f)

    print(f"\nTraining complete.")
    print(f"Policy saved to: {policy_path}")
    print(f"Results saved to: {results_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    train(args.config)
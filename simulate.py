import numpy as np

class GarbageEnv:
    def __init__(self):
        self.grid_size = 5
        self.depot = (4, 0)
        self.bins = [(0, 2), (1, 4), (3, 1), (4, 4)]
        self.actions = ['move_N', 'move_S', 'move_E', 'move_W', 'collect', 'return']
        self.reset()

    def reset(self):
        self.truck = list(self.depot)
        self.bin_status = [1 if np.random.rand() < 0.8 else 0 for _ in self.bins]
        self.capacity = 5
        self.steps = 0
        self.total_reward = 0
        self.bins_collected = 0
        return self._get_state()

    def _get_state(self):
        return (
            self.truck[0],
            self.truck[1],
            tuple(self.bin_status),
            self.capacity
        )

    def step(self, action_idx):
        action = self.actions[action_idx]
        reward = -1
        done = False

        if action == 'move_N':
            self.truck[0] = max(0, self.truck[0] - 1)
        elif action == 'move_S':
            self.truck[0] = min(self.grid_size - 1, self.truck[0] + 1)
        elif action == 'move_E':
            self.truck[1] = min(self.grid_size - 1, self.truck[1] + 1)
        elif action == 'move_W':
            self.truck[1] = max(0, self.truck[1] - 1)
        elif action == 'collect':
            pos = tuple(self.truck)
            if pos in self.bins:
                i = self.bins.index(pos)
                if self.bin_status[i] == 1 and self.capacity > 0:
                    self.bin_status[i] = 0
                    self.capacity -= 1
                    self.bins_collected += 1
                    reward = 10
                else:
                    reward = -3
            else:
                reward = -3
        elif action == 'return':
            if tuple(self.truck) == self.depot:
                self.capacity = 5
                reward = 20 if all(s == 0 for s in self.bin_status) else 2
            else:
                self.truck = list(self.depot)
                reward = -2

        self.steps += 1
        self.total_reward += reward

        if all(s == 0 for s in self.bin_status) and tuple(self.truck) == self.depot:
            done = True
            reward += 20

        if self.steps >= 60:
            done = True

        return self._get_state(), reward, done

    def get_waiting_time(self):
        full_bins = sum(self.bin_status)
        return full_bins * 5.0
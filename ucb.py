import numpy as np
from base import Agent, MultiArmedBandit
import matplotlib.pyplot as plt
import math


class UCBAgent(Agent):
    # Add fields
    reward_memory: np.ndarray  # A per arm value of how much reward was gathered
    count_memory: np.ndarray  # An array of the number of times an arm is pulled

    def __init__(
        self,
        time_horizon,
        bandit: MultiArmedBandit,
    ):
        super().__init__(time_horizon, bandit)
        self.reward_memory = np.zeros(len(bandit.arms))
        self.count_memory = np.zeros(len(bandit.arms))
        self.time_step = 0
        

    def give_pull(self):
        Q_values = self.reward_memory / self.count_memory
        ucb_values = np.array(Q_values + math.sqrt((2*math.log(self.time_step))/self.count_memory))
        best_arm = np.argmax(ucb_values)
        reward = self.bandit.pull(best_arm)
        self.reinforce(reward, best_arm)

    def reinforce(self, reward, arm):
        self.count_memory[arm] += 1
        self.reward_memory[arm] += reward
        self.time_step += 1
        self.rewards.append(reward)

    def plot_arm_graph(self):
        raise NotImplementedError


# Code to test
if __name__ == "__main__":
    # Init Bandit
    TIME_HORIZON = 10_000
    bandit = MultiArmedBandit(np.array([0.23, 0.55, 0.76, 0.44]))
    agent = UCBAgent(TIME_HORIZON, bandit)  ## Fill with correct constructor

    # Loop
    for i in range(TIME_HORIZON):
        agent.give_pull()

    # Plot curves
    agent.plot_reward_vs_time_curve()
    agent.plot_arm_graph()
    bandit.plot_cumulative_regret()

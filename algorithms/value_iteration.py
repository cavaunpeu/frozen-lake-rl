import numpy as np
from algorithms.base import BaseAlgorithm


def value_iteration(env, discount_factor, theta):
    V = np.zeros(env.observation_space.n)
    policy = np.ones([env.observation_space.n, env.action_space.n]) / env.action_space.n
    while True:
        delta = 0
        for s in range(env.observation_space.n):
            q = np.zeros(env.action_space.n)
            for a in range(env.action_space.n):
                for prob, next_state, reward, done in env.unwrapped.P[s][a]:
                    q[a] += prob * (reward + discount_factor * V[next_state])
            best_action = np.argmax(q)
            v = q[best_action]
            policy[s] = np.eye(env.action_space.n)[best_action]
            delta = max(delta, np.abs(v - V[s]))
            V[s] = v
        if delta < theta:
            break
    return policy, V


class ValueIterationAlgorithm(BaseAlgorithm):
    def __init__(self, env, discount_factor=0.9, theta=1e-9):
        super().__init__(env)
        self.discount_factor = discount_factor
        self.theta = theta

    def run(self):
        policy, V = value_iteration(self.env, self.discount_factor, self.theta)
        return policy, V

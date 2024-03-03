import numpy as np
from algorithms.base import BaseAlgorithm


def one_step_lookahead(env, state, V, discount_factor):
    q = np.zeros(env.action_space.n)
    for a in range(env.action_space.n):
        for prob, next_state, reward, done in env.unwrapped.P[state][a]:
            q[a] += prob * (reward + discount_factor * V[next_state])
    return q


def value_iteration(env, discount_factor, theta):
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        for s in range(env.observation_space.n):
            q = one_step_lookahead(env, s, V, discount_factor)
            v = np.max(q)
            delta = max(delta, np.abs(v - V[s]))
            V[s] = v
        if delta < theta:
            break
    return V


def extract_policy(env, V, discount_factor):
    policy = np.zeros([env.observation_space.n, env.action_space.n])
    for s in range(env.observation_space.n):
        q = one_step_lookahead(env, s, V, discount_factor)
        best_action = np.argmax(q)
        policy[s, best_action] = 1.0
    return policy


class ValueIterationAlgorithm(BaseAlgorithm):
    def __init__(self, env, discount_factor=0.9, theta=1e-9):
        super().__init__(env)
        self.discount_factor = discount_factor
        self.theta = theta

    def run(self):
        V = value_iteration(self.env, self.discount_factor, self.theta)
        # Create a deterministic policy using the optimal value function
        policy = extract_policy(self.env, V, self.discount_factor)
        return policy, V

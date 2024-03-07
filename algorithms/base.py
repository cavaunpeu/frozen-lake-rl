import numpy as np


class BaseAlgorithm:
    def __init__(self, env):
        self.env = env

    def build_policy(self):
        raise NotImplementedError("Must be implemented by subclass.")


def one_step_lookahead(env, state, V, discount_factor):
    q = np.zeros(env.action_space.n)
    for a in range(env.action_space.n):
        for prob, next_state, reward, done in env.unwrapped.P[state][a]:
            q[a] += prob * (reward + discount_factor * V[next_state])
    return q

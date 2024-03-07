import numpy as np
from algorithms.base import BaseAlgorithm, one_step_lookahead


def value_iteration(env, discount_factor, theta, synchronous=False):
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        V_ = np.zeros_like(V) if synchronous else V
        for s in range(env.observation_space.n):
            q = one_step_lookahead(env, s, V, discount_factor)
            v = np.max(q)
            delta = max(delta, np.abs(v - V[s]))
            V_[s] = v
        if delta < theta:
            break
        # If synchronous, replace value function with the new one.
        # If aysynchronous, replace value function with itself.
        V = V_
    return V


def extract_policy(env, V, discount_factor):
    policy = np.zeros([env.observation_space.n, env.action_space.n])
    for s in range(env.observation_space.n):
        q = one_step_lookahead(env, s, V, discount_factor)
        best_action = np.argmax(q)
        policy[s, best_action] = 1.0
    return policy


class ValueIterationAlgorithm(BaseAlgorithm):
    def __init__(self, env, discount_factor=0.9, theta=1e-9, synchronous=False):
        super().__init__(env)
        self.discount_factor = discount_factor
        self.theta = theta
        self.synchronous = synchronous

    def build_policy(self):
        V = value_iteration(
            self.env, self.discount_factor, self.theta, self.synchronous
        )
        # Create a deterministic policy using the optimal value function
        policy = extract_policy(self.env, V, self.discount_factor)
        return lambda state: np.argmax(policy[state])


class SynchronousValueIterationAlgorithm(ValueIterationAlgorithm):
    def __init__(self, env, discount_factor=0.9, theta=1e-9):
        super().__init__(env, discount_factor, theta, synchronous=True)


class AsynchronousValueIterationAlgorithm(ValueIterationAlgorithm):
    def __init__(self, env, discount_factor=0.9, theta=1e-9):
        super().__init__(env, discount_factor, theta, synchronous=False)

import numpy as np


def policy_evaluation(policy, env, discount_factor=1.0, theta=1e-9):
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        for s in range(env.observation_space.n):
            v = 0
            for a, action_prob in enumerate(policy[s]):
                for prob, next_state, reward, done in env.unwrapped.P[s][a]:
                    v += action_prob * prob * (reward + discount_factor * V[next_state])
            delta = max(delta, np.abs(V[s] - v))
            V[s] = v
        if delta < theta:
            break
    return V


def policy_improvement(V, env, discount_factor=1.0):
    policy = np.ones([env.observation_space.n, env.action_space.n]) / env.action_space.n
    for s in range(env.observation_space.n):
        q = np.zeros(env.action_space.n)
        for a in range(env.action_space.n):
            for prob, next_state, reward, done in env.unwrapped.P[s][a]:
                q[a] += prob * (reward + discount_factor * V[next_state])
        best_action = np.argmax(q)
        policy[s] = np.eye(env.action_space.n)[best_action]
    return policy


def policy_iteration(env, discount_factor=0.9):
    policy = np.ones([env.observation_space.n, env.action_space.n]) / env.action_space.n
    while True:
        V = policy_evaluation(policy, env, discount_factor)
        new_policy = policy_improvement(V, env, discount_factor)
        if np.allclose(new_policy, policy):
            break
        policy = new_policy
    return policy, V

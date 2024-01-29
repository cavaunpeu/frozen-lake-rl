import gymnasium as gym
import numpy as np


def policy_evaluation(policy, env, discount_factor=1.0, theta=0.0001):
    """
    Evaluate a policy given an environment and a full description of the environment's dynamics.
    """
    # Start with a random (all 0) value function
    V = np.zeros(env.observation_space.n)
    while True:
        delta = 0
        # For each state, perform a "full backup"
        for s in range(env.observation_space.n):
            v = 0
            # Look at the possible next actions
            for a, action_prob in enumerate(policy[s]):
                # For each action, look at the possible next states...
                for prob, next_state, reward, done in env.P[s][a]:
                    # Calculate the expected value
                    v += action_prob * prob * (reward + discount_factor * V[next_state])
            # How much our value function changed (across any states)
            delta = max(delta, np.abs(v - V[s]))
            V[s] = v
        # Stop evaluating once our value function change is below a threshold
        if delta < theta:
            break
    return np.array(V)


def policy_improvement(env, V, discount_factor=1.0):
    """
    Given the value function from policy evaluation, determine an improved policy.
    """
    policy = (
        np.zeros([env.observation_space.n, env.action_space.n]) / env.action_space.n
    )
    for s in range(env.observation_space.n):
        # One step lookahead to find the best action for this state
        A = one_step_lookahead(env, s, V, discount_factor)
        best_action = np.argmax(A)
        # Always take the best action
        policy[s, best_action] = 1.0
    return policy


def one_step_lookahead(env, state, V, discount_factor):
    """
    Helper function to calculate the value for all actions in a given state.
    """
    A = np.zeros(env.action_space.n)
    for a in range(env.action_space.n):
        for prob, next_state, reward, done in env.P[state][a]:
            A[a] += prob * (reward + discount_factor * V[next_state])
    return A


# Create the FrozenLake environment
env = gym.make(
    "FrozenLake-v1",
    desc=None,
    map_name="4x4",
    is_slippery=False,
    render_mode="rgb_array",
)

# Start with a random policy
policy = np.ones([env.observation_space.n, env.action_space.n]) / env.action_space.n

# Run policy iteration
iter_count = 0
while True:
    iter_count += 1
    # Evaluate the current policy
    V = policy_evaluation(policy, env)

    # Improve the policy
    new_policy = policy_improvement(env, V)

    # Check if the new policy is the same as the old policy
    if np.all(policy == new_policy):
        print(f"Policy converged at iteration {iter_count}.")
        break

    policy = new_policy

# Print the final policy
print("Final Policy (0=left, 1=down, 2=right, 3=up):")
print(np.reshape(np.argmax(policy, axis=1), env.shape))
env.close()

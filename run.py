import argparse
import numpy as np
import gymnasium as gym
from policy_iteration import policy_iteration


def run_policy(env, policy):
    state, _ = env.reset()
    done = False
    while not done:
        action = np.argmax(policy[state])
        state, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated:
            if reward:
                print("Reached the goal!")
            else:
                print("Fell into a hole.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run policy iteration on FrozenLake.")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize the policy running on the environment.",
    )
    args = parser.parse_args()

    env = gym.make(
        "FrozenLake-v1",
        desc=None,
        map_name="4x4",
        is_slippery=False,
        render_mode="human",
    )
    policy, V = policy_iteration(env)

    print("Policy Iteration has completed.")
    print("Policy Probability Distribution:")
    print(policy)
    print("Value Function:")
    print(V)

    if args.visualize:
        run_policy(env, policy)

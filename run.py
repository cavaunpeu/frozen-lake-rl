import argparse
import gymnasium as gym
import numpy as np
from algorithms.policy_iteration import PolicyIterationAlgorithm
from algorithms.value_iteration import (
    AsynchronousValueIterationAlgorithm,
    SynchronousValueIterationAlgorithm,
)


ALGORITHMS = {
    "PolicyIteration": PolicyIterationAlgorithm,
    "SynchronousValueIteration": SynchronousValueIterationAlgorithm,
    "AsynchronousValueIteration": AsynchronousValueIterationAlgorithm,
}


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
    parser = argparse.ArgumentParser(
        description="Run a specified algorithm on FrozenLake."
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="PolicyIteration",
        help="The algorithm to run.",
        choices=ALGORITHMS.keys(),
    )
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

    if args.algorithm in ALGORITHMS:
        algorithm_class = ALGORITHMS[args.algorithm]
        algorithm = algorithm_class(env)
        policy, V = algorithm.run()

        print(f"{args.algorithm} has completed.")
        print("Policy Probability Distribution:")
        print(policy)
        print("Value Function:")
        print(V)

        if args.visualize:
            run_policy(env, policy)
    else:
        print(f"Algorithm '{args.algorithm}' not recognized.")

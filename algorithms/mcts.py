from typing import Optional
import numpy as np

from algorithms.base import BaseAlgorithm


def argmax_random_tie(array) -> int:
    max_value = np.max(array)
    candidates = np.flatnonzero(array == max_value)
    return np.random.choice(candidates).astype(int)


class Model:
    def __init__(self, env):
        self.env = env

    def sample_next_state(self, state: int, action: int) -> tuple[int, float, bool]:
        transitions = self.env.unwrapped.P[state][action]
        probs, next_states, rewards, dones = zip(*transitions)
        idx = np.random.choice(len(probs))
        state = next_states[idx]
        reward = rewards[idx]
        done = dones[idx]
        return state, reward, done


class Node:
    def __init__(
        self,
        state: int,
        action: Optional[int],
        parent: Optional["Node"],
        model: Model,
    ) -> None:
        self.state = state
        self.action = action
        self.parent = parent
        self.model = model
        self.explored_actions = set()

    def create_child_node(self, action) -> tuple["Node", float, bool, bool]:
        """
        Create a child node by taking the specified action.
        """
        expanded = action not in self.explored_actions
        self.explored_actions.add(action)
        state, reward, done = self.model.sample_next_state(self.state, action)
        return Node(state, action, self, self.model), reward, done, expanded


class MonteCarloTreeSearch(BaseAlgorithm):
    def __init__(self, env, num_simulations=1000, max_depth=10, c=1):
        super().__init__(env)
        self.model = Model(env)
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c = c
        self.Q = np.zeros((env.observation_space.n, env.action_space.n))
        self.N = np.zeros((env.observation_space.n, env.action_space.n))
        self.call_count = 0
        self.parent: Optional[Node] = None
        self.prev_action = None

    def exploration_policy(self, state: int, action: int) -> float:
        s, a = state, action
        if self.N[s, a] == 0:
            return float("inf")
        N_s = self.N[s, :].sum()
        return float(self.Q[s, a] + self.c * np.log(N_s / self.N[s, a]))

    def _run(self, state):
        root = Node(
            state=state,
            parent=self.parent,
            action=self.prev_action,
            model=self.model,
        )
        # Perform rollouts
        for _ in range(self.num_simulations):
            # Start at root
            node = root
            # Selection and expansion
            expanded, done = False, False
            while not (expanded or done):
                if not node.explored_actions:
                    # Since all UCB scores will be equal, sample action uniformly
                    # Should really use argmax_random_tie...
                    action = self.env.action_space.sample()
                else:
                    scores = [
                        self.exploration_policy(node.state, a)
                        for a in range(self.env.action_space.n)
                    ]
                    action = np.argmax(scores).astype(int)
                node, reward, done, expanded = node.create_child_node(action)
            # Simulate (simulate rollout until game ends, or max depth reached)
            depth = 0
            state = node.state
            while not (done or depth >= self.max_depth):
                action = self.env.action_space.sample()
                state, reward, done = self.model.sample_next_state(state, action)
                depth += 1
            # Backpropagation (update node statistics)
            while node.parent:
                action, state = node.action, node.parent.state
                self.N[state, action] += 1
                self.Q[state, action] += (reward - self.Q[state, action]) / self.N[
                    state, action
                ]
                node = node.parent
        # Take action, reset root
        self.parent = root
        action = argmax_random_tie(self.Q[root.state, :])
        self.prev_action = action
        return action

    def build_policy(self):
        return lambda state: self._run(state)

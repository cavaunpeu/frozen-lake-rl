from typing import Optional
import numpy as np

from algorithms.base import BaseAlgorithm


class Node:
    def __init__(
        self,
        state: int,
        action: Optional[int],
        parent: Optional["Node"],
        env,
    ) -> None:
        self.state = state
        self.action = action
        self.parent = parent
        self.env = env
        self._children = []

    @property
    def is_leaf_node(self) -> bool:
        """
        If we have not yet expanded this node, it is a leaf node.
        """
        return not bool(self._children)

    @property
    def children(self):
        if not self._children:
            self._children = self._generate_children()
        return self._children

    def _generate_children(self):
        children = []
        for action in range(self.env.action_space.n):
            for _, next_state, _, _ in self.env.unwrapped.P[self.state][action]:
                children.append(
                    Node(
                        state=next_state,
                        action=action,
                        parent=self,
                        env=self.env,
                    )
                )
        return children


class MonteCarloTreeSearch(BaseAlgorithm):
    def __init__(self, env, num_simulations=3, max_depth=8, c=2):
        super().__init__(env)
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c = c
        self.Q = np.zeros((env.observation_space.n, env.action_space.n))
        self.N = np.zeros((env.observation_space.n, env.action_space.n))
        self.call_count = 0
        self.parent: Optional[Node] = None
        self.prev_action = None

    def exploration_policy(self, node: Node) -> float:
        if node.parent is None:
            raise ValueError("Cannot explore root node.")
        s, a = node.parent.state, node.action
        if self.N[s, a] == 0:
            return float("inf")
        N_s = self.N[s, :].sum()
        return float(self.Q[s, a] + self.c * np.log(N_s / self.N[s, a]))

    def _select_child(self, children: list[Node]) -> Node:
        return max(children, key=self.exploration_policy)

    def _run(self, state):
        root = Node(
            state=state,
            parent=self.parent,
            action=self.prev_action,
            env=self.env,
        )
        # Perform rollouts
        for _ in range(self.num_simulations):
            # Start at root
            node = root
            # Selection (select a leaf node)
            while True:
                if node.is_leaf_node:
                    break
                node = self._select_child(node.children)
            # Expansion (expand children, select one to rollout)
            # NB: If scores are the same, first child will always be selected.
            node = self._select_child(node.children)
            # Simulate (simulate rollout)
            done = False
            depth = 0
            state = node.state
            while not (done or depth >= self.max_depth):
                action = self.env.action_space.sample()
                transitions = self.env.unwrapped.P[state][action]
                probs, next_states, rewards, dones = zip(*transitions)
                idx = np.random.choice(len(probs))
                state, reward, done = next_states[idx], rewards[idx], dones[idx]
                depth += 1
            # Backpropagation (update node statistics)
            while node.parent:
                action, state = node.action, node.state
                self.N[state, action] += 1
                self.Q[state, action] += (reward - self.Q[state, action]) / self.N[
                    state, action
                ]
                node = node.parent
        # Take action, reset root
        self.parent = root
        child = max(root.children, key=lambda node: node.value)
        action = child.action
        self.prev_action = action
        return action

    def build_policy(self):
        return lambda state: self._run(state)

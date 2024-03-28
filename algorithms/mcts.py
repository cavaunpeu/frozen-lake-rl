from copy import deepcopy
from typing import Optional
import numpy as np

from algorithms.base import BaseAlgorithm


class Node:
    def __init__(
        self,
        state: int,
        action: Optional[int],
        parent: Optional["Node"],
        reward: float,
        done: bool,
        env,
    ) -> None:
        self.state = state
        self.action = action
        self.parent = parent
        self.reward = reward
        self.done = done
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
        state = self.state
        children = []
        for action in range(self.env.action_space.n):
            self.env.s = state
            state_, reward, terminated, truncated, info = self.env.step(action)
            children.append(
                Node(
                    state=state_,
                    action=action,
                    parent=self,
                    reward=reward,
                    done=terminated or truncated,
                    env=self.env,
                )
            )
        return children


class MonteCarloTreeSearch(BaseAlgorithm):
    def __init__(self, env, num_simulations=3, max_depth=8, c=2):
        env = deepcopy(env)
        super().__init__(env)
        self.env.reset()
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c = c
        self.Q = np.zeros((env.observation_space.n, env.action_space.n))
        self.N = np.zeros((env.observation_space.n, env.action_space.n))
        self.call_count = 0
        self.root = None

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
        if not self.root:
            # Input state is only used once; it is computed implicitly below.
            self.root = Node(
                state=state,
                parent=None,
                action=None,
                reward=0,
                done=False,
                env=self.env,
            )
        import pdb

        pdb.set_trace()
        # Perform rollouts
        for _ in range(self.num_simulations):
            # Start at root
            node = self.root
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
            while not (done or depth >= self.max_depth):
                node = self._select_child(node.children)
                done = node.done
                depth += 1
            reward = node.reward
            # Backpropagation (update node statistics)
            while node.parent:
                action, state = node.action, node.state
                self.N[state, action] += 1
                self.Q[state, action] += (reward - self.Q[state, action]) / self.N[
                    state, action
                ]
                node = node.parent
        # Take action, reset root
        self.root = self._select_child(self.root.children)
        print(
            f"Root action: {self.root.action}, which moves us into state: {self.root.state}"
        )
        return self.root.action

    def build_policy(self):
        return lambda state: self._run(state)

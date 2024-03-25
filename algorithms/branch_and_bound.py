from algorithms.base import BaseAlgorithm
from algorithms.value_iteration import value_iteration


class BranchAndBound(BaseAlgorithm):
    def __init__(self, env, discount_factor=0.9, max_depth=8):
        super().__init__(env)
        self.discount_factor = discount_factor
        self.max_depth = max_depth
        self.V = value_iteration(self.env, self.discount_factor, 1e-9)
        self.call_count = 0

    def _forward_search(self, state, depth, global_best_utility) -> float | int:
        self.call_count += 1
        if depth == 0.0:
            return 0.0
        best_utility = float("-inf")
        best_action = -1
        for action in range(self.env.action_space.n):
            utility = 0
            for prob, next_state, reward, done in self.env.unwrapped.P[state][action]:
                estimate = reward + self.discount_factor * self.V[next_state]
                if estimate < global_best_utility:
                    continue
                utility += prob * (
                    reward
                    + self.discount_factor
                    * self._forward_search(next_state, depth - 1, global_best_utility)
                )
            if utility > best_utility:
                best_utility = utility
                best_action = action
                global_best_utility = max(global_best_utility, utility)

        if depth == self.max_depth:
            return best_action
        return best_utility

    def build_policy(self):
        return lambda state: self._forward_search(state, self.max_depth, float("-inf"))

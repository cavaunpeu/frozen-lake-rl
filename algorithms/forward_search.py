from algorithms.base import BaseAlgorithm


class ForwardSearch(BaseAlgorithm):
    def __init__(self, env, discount_factor=0.9, max_depth=8):
        super().__init__(env)
        self.discount_factor = discount_factor
        self.max_depth = max_depth

    def _forward_search(self, state, depth) -> float | int:
        if depth == 0.0:
            return 0.0
        best_utility = float("-inf")
        best_action = -1
        for action in range(self.env.action_space.n):
            utility = 0
            for prob, next_state, reward, done in self.env.unwrapped.P[state][action]:
                utility += prob * (
                    reward
                    + self.discount_factor * self._forward_search(next_state, depth - 1)
                )
            if utility > best_utility:
                best_utility = utility
                best_action = action
        if depth == self.max_depth:
            return best_action
        return best_utility

    def build_policy(self):
        return lambda state: self._forward_search(state, self.max_depth)

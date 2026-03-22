from .two_player_games.state import State
from .two_player_games.player import Player
from .two_player_games.move import Move
from typing import Callable, Optional, Tuple
from random import choice


class Minimax:
    """
    A class that implements the minimax algorithm with alpha beta pruning for the game interface.

    Attributes:
        max_player (Player): The maximizing player.
        heuristic (Callable): The function that implements the heuristic for the given game.
    """
    def __init__(self, max_player: Player, heuristic: Callable[[State], float]):
        """
        Initializes a Minimax object.

        Parameters:
            max_player (Player): The maximizing player.
            heuristic (Callable): The function that implements the heuristic for the given game.
        """
        self._max_player = max_player
        self._heuristic = heuristic

    def get_minimax(self, depth: int, state: State,
                    alpha: float = float("-inf"), beta: float = float("inf")
                    ) -> Tuple[float, Optional[Move]]:
        """
        Implements the minimax algorithm with alpha beta pruning.

        Parameters:
            depth (int): The maximum search depth.
            state (State): The current game step.
            alpha (float): The current alpha value.
            beta (float): The current beta value.

        Returns:
            tuple: A tuple containing the best heuristic value and the best move (if it exists).
        """
        if depth == 0 or state.is_finished():
            return self.grade(state), None

        best_moves = list()

        if state.get_current_player() == self._max_player:
            value = float("-inf")
            for move in state.get_moves():
                next_state = state.make_move(move)
                next_value, _ = self.get_minimax(depth - 1, next_state, alpha, beta)
                if next_value > value or next_value == value == float("-inf"):
                    value = next_value
                    best_moves = [move]
                elif next_value == value and value != float("-inf"):
                    best_moves.append(move)
                alpha = max(alpha, value)
                if alpha >= beta:
                    break

        else:  # current_player == min_player
            value = float("inf")
            for move in state.get_moves():
                next_state = state.make_move(move)
                next_value, _ = self.get_minimax(depth - 1, next_state, alpha, beta)
                if next_value < value or next_value == value == float("inf"):
                    value = next_value
                    best_moves = [move]
                elif next_value == value and value != float("inf"):
                    best_moves.append(move)
                beta = min(beta, value)
                if beta <= alpha:
                    break

        best_move = choice(best_moves) if best_moves else None
        return value, best_move

    def grade(self, state: State) -> float:
        """
        Returns a heuristic value for the given state.

        Parameters:
            state (State): The state to evaluate using the heuristic.

        Returns:
            float: The heuristic value.
        """
        if state.get_winner() == self._max_player:
            return float("inf")
        elif not state.get_winner():
            return self._heuristic(state)
        else:
            return float("-inf")

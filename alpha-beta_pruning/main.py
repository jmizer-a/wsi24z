from src.two_player_games.games.nim import Nim, NimState
from src.minimax import Minimax
import matplotlib.pyplot as plt
from typing import List, Any


def nim_heuristic(state: NimState) -> float:
    """
    Evaluates a Nim game state using nim-sum.

    Parameters:
        state (NimState): The evaluated game state.

    Returns:
        float: The heuristic value.
    """
    nim_sum = 0
    for heap in state.heaps:
        nim_sum ^= heap
    return -1 * nim_sum


def get_first_winrate(first_depth: int, second_depth: int, iters: int) -> str:
    """
    Returns the win rate of the first player in the given amount of tries.

    Parameters:
        first_depth (int): The search depth of the first player.
        second_depth (int): The search depth of the second player.
        iters (int): The amount of tries to perform.

    Returns:
        str: A formatted win rate.
    """
    first_wins = 0
    for _ in range(iters):
        game = Nim()
        move_picker = Minimax(game.first_player, nim_heuristic)

        while not game.is_finished():
            if game.get_current_player() == game.first_player:
                game.make_move(move_picker.get_minimax(first_depth, game.state)[1])
            else:
                game.make_move(move_picker.get_minimax(second_depth, game.state)[1])

        if game.get_winner() == game.first_player:
            first_wins += 1

    return f"{round(first_wins / iters, 3):.3f}"


def draw_table(file_name: str, data: List[List[Any]],
               col_labels: List[str], row_labels: List[str]
               ) -> None:
    """
    Draws tables based on the given data.

    Parameters:
        file_name (str): The name of the file containing the generated table.
        data (list): A list of test results.
    """

    ax = plt.subplots()[1]
    plt.subplots_adjust(top=0.7)
    plt.title("1st player's winrate for different search depths: ")

    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.set_frame_on(False)

    table = plt.table(cellText=data, colLabels=col_labels, rowLabels=row_labels,
                      cellLoc='center', loc='center')
    table.scale(1, 2)

    plt.savefig(file_name, bbox_inches='tight', dpi=300)


def main():
    """
    Main function that showcases the project.
    """
    game = Nim()
    picker = Minimax(game.first_player, nim_heuristic)
    print(game)
    while not game.is_finished():
        move = picker.get_minimax(5, game.state)[1]
        game.make_move(move)
        print(game)

    data = [[get_first_winrate(i, j, 10) for i in range(2, 8)] for j in range(2, 8)]
    col_labels = [f"1st:={i}" for i in range(2, 8)]
    row_labels = [f"2nd:={i}" for i in range(2, 8)]
    draw_table("n_vs_m.png", data, col_labels, row_labels)


if __name__ == "__main__":
    main()

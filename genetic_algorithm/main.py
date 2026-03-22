from src.genetic_solver import GeneticSolver
from src.ev_function import evaluate
from random import choice, uniform
from typing import List, Union
import numpy as np
import matplotlib.pyplot as plt


def test_population_sizes(solver: GeneticSolver,
                          population_sizes: List[int]) -> List[List[Union[int, float]]]:
    """
    Tests the given population sizes for the given solver instance.

    Parameters:
        solver (GeneticSolve): The solver that performs the genetic algorithm.
        population_sizes (list): The population sizes to be tested.

    Returns:
        list: A list containing the test's results.
    """

    results = list()

    for population_size in population_sizes:
        best_values = list()
        avg_values = list()
        std_devs = list()

        for _ in range(25):
            specimen = [choice([0, 1]) for _ in range(200)]
            population = [[1 - bit if uniform(0, 1) > 0.9 else bit for bit in specimen]
                          for _ in range(population_size)]
            result = solver.solve(population, evaluate)
            values = [evaluate(x) for x in result[1]]
            best_values.append(result[0][1])
            avg_values.append(np.mean(values))
            std_devs.append(np.std(values))

        results.append([population_size, np.mean(best_values),
                       np.std(best_values), np.mean(avg_values), np.mean(std_devs)])

    return results


def draw_table(file_name: str, data: List[List[Union[int, float]]]) -> None:
    """
    Draws tables based on the given test results.

    Parameters:
        file_name (str): The name of the file containing the generated table.
        data (list): A list of test results.
    """

    labels = ['Population size',
              'Avg best value',
              'σ of best values',
              'Avg avg population value',
              'Avg σ of avg values']

    ax = plt.subplots()[1]

    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.set_frame_on(False)

    table = plt.table(cellText=data, colLabels=labels, cellLoc='center', loc='center')
    table.scale(1, 2)

    plt.savefig(file_name, bbox_inches='tight', dpi=300)


def main():
    """
    Performs tests and showcases a working set of hyperparams.
    """
    solver = GeneticSolver(100, 0.05)

    specimen = [choice([0, 1]) for _ in range(200)]
    population = [[1 if uniform(0, 1) > 0.90 else bit for bit in specimen] for _ in range(1000)]

    print(f'Best result: {solver.solve(population, evaluate)[0][1]}')
    print(f'For params: {solver.get_parameters()}')

    population_sizes = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    draw_table('test_populations.png', test_population_sizes(solver, population_sizes))


if __name__ == "__main__":
    main()

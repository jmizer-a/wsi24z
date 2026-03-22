import random
import matplotlib.pyplot as plt
import numpy as np
from typing import Callable, List, Union
from src.gradient_descent_solver import GradientDescentSolver
from src.functions import grad_f, grad_g, f, g


def test_learning_rate(learning_rate: float,
                       function_grad: Callable[[List[float]], List[float]],
                       points: List[List[float]],
                       halt_magnitude: float = 0.1**6,
                       max_number_of_iterations: int = 10**6
                       ) -> List[Union[float, str, List[float]]]:
    """
    Tests the given learning rate for the given function gradient and starting points.

    Parameters:
        learning_rate (float): The tested learning rate.
        function_grad (callable): The gradient of the tested function.
        points (list): The list of points that the learning rate is tested on.
        halt_magnitude (float): The magnitude of the gradient at which the algorithm stops.
        max_number_of_iterations (int): The maximum iterations the algorithm may reach.

    Returns:
        list: A list containing the test's results.
    """

    optimizer = GradientDescentSolver(learning_rate, halt_magnitude, max_number_of_iterations)

    try:
        results = [optimizer.solve(function_grad, point) for point in points]

    except OverflowError:
        return [learning_rate, 'Not found', '-', '-']

    avg_f_point = [sum(column) / len(points) for column in zip(*[result[0] for result in results])]
    avg_iters = np.mean([len(result[1]) for result in results])
    iter_st_dev = np.std([len(result[1]) for result in results])

    return [learning_rate, avg_f_point, avg_iters, iter_st_dev]


def draw_table(file_name: str, data: List[List[Union[float, str, List[float]]]]) -> None:
    """
    Draws tables based on the given test results.

    Parameters:
        file_name (str): The name of the file containing the generated table.
        data (list): A list of test results.
    """

    labels = ['β',
              'Average end point',
              'Average number of iterations',
              'σ of the number of iterations']

    ax = plt.subplots()[1]

    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.set_frame_on(False)

    table = plt.table(cellText=data, colLabels=labels, cellLoc='center', loc='center')
    table.scale(1, 2)

    plt.savefig(file_name, bbox_inches='tight', dpi=300)


def plot_f(file_name: str,
           plot_name: str,
           learning_rate: float,
           starting_point: List[float],
           halt_magnitude: float = 0.1**6,
           max_number_of_iterations: int = 10**6) -> None:
    """
    Plots the function f(x) and visualizes the gradient descent based on optimizer params.

    Parameters:
        file_name (str): The name of the file containing the generated plot.
        plot_name (str): The name displayed above the plot.
        learning_rate (float): The optimizer's learning rate.
        starting_point (list): The optimizer's starting point.
        halt_magnitude (float): The magnitude of the gradient at which the algorithm stops.
        max_number_of_iterations (int): The maximum iterations the algorithm may reach.
    """

    optimizer = GradientDescentSolver(learning_rate, halt_magnitude, max_number_of_iterations)

    points_x = [x[0] for x in optimizer.solve(grad_f, starting_point)[1]]
    points_y = [f([point]) for point in points_x]

    x_values = np.linspace(-2, 2, 200)
    y_values = [f([x]) for x in x_values]

    plt.plot(x_values, y_values)

    plt.scatter(points_x, points_y, color='red', zorder=5, s=10)

    plt.plot(points_x, points_y, color='red', linestyle='--', linewidth=1)

    plt.xlabel('x')
    plt.ylabel('y')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.grid(True)
    plt.title(plot_name, loc='center')
    plt.legend()
    plt.savefig(file_name)
    plt.clf()


def plot_g(file_name: str,
           plot_name: str,
           learning_rate: float,
           starting_point: List[float],
           halt_magnitude: float = 0.1**6,
           max_number_of_iterations: int = 10**6) -> None:
    """
    Plots the function g(x) and visualizes the gradient descent based on optimizer params.

    Parameters:
        file_name (str): The name of the file containing the generated plot.
        plot_name (str): The name displayed above the plot.
        learning_rate (float): The optimizer's learning rate.
        starting_point (list): The optimizer's starting point.
        halt_magnitude (float): The magnitude of the gradient at which the algorithm stops.
        max_number_of_iterations (int): The maximum iterations the algorithm may reach.
    """

    optimizer = GradientDescentSolver(learning_rate, halt_magnitude, max_number_of_iterations)

    points_x = optimizer.solve(grad_g, starting_point)[1]
    points_x1, points_x2 = list(zip(*points_x))

    x1_values = np.linspace(-2, 3, 200)
    x2_values = np.linspace(-4, 1, 200)

    x1, x2 = np.meshgrid(x1_values, x2_values)

    y = np.array([[g([x1, x2]) for x1, x2 in zip(row_x1, row_x2)]
                 for row_x1, row_x2 in zip(x1, x2)])

    plt.figure()

    contour = plt.contour(x1, x2, y, levels=10)

    plt.clabel(contour, inline=True, fontsize=8)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.colorbar(contour)

    plt.scatter(points_x1, points_x2, color='red', zorder=5, s=10)

    plt.plot(points_x1, points_x2, color='red', linestyle='--', linewidth=1)

    plt.title(plot_name, loc='center')
    plt.legend()
    plt.savefig(file_name)
    plt.clf()


def main():
    """
    Performs tests using randomized data and visualizes it using set data.
    """
    f_starting_points = [[random.uniform(-1.9, 1.9)] for _ in range(50)]
    g_starting_points = [[random.uniform(-2.0, 2.0), random.uniform(-2.0, 2.0)] for _ in range(50)]

    f_learning_rates = [0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.3]
    g_learning_rates = [0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5]

    data_f = [test_learning_rate(l_r, grad_f, f_starting_points) for l_r in f_learning_rates]
    data_g = [test_learning_rate(l_r, grad_g, g_starting_points) for l_r in g_learning_rates]

    draw_table('learning_rates_f.png', data_f)
    draw_table('learning_rates_g.png', data_g)

    plot_g('g_global.png', 'g(x) Global minimum found', 1.3, [0.0, -3.0])
    plot_g('g_local.png', 'g(x) Local minimum found', 1.3, [1.0, -3.0])
    plot_f('f_big_lr.png', 'f(x) Big learning rate', 0.25, [1.9])
    plot_f('f_small_lr.png', 'f(x) Small learning rate', 0.05, [1.9])

    optimizer_f = GradientDescentSolver(0.25, 0.1**6, 10**6)
    optimizer_g = GradientDescentSolver(1.3, 0.1**6, 10**6)

    print(f'Minimum f(x): {optimizer_f.solve(grad_f, [1.9])[0]}')
    print(f'Minimum g(x): {optimizer_g.solve(grad_g, [0.0, -3.0])[0]}')


if __name__ == "__main__":
    main()

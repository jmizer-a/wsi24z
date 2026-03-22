import numpy as np
from typing import List, Callable, Tuple, Dict, Union
from .solver import Solver


class GradientDescentSolver(Solver):
    """
    An optimizer class.

    Attributes:
        learning_rate (float): The learning rate or step size of the optimizer.
        halt_magnitude (float): The magnitude of the gradient at which the algorithm stops.
        max_number_of_iterations (int): The maximum iterations the algorithm may reach.
        current_point (list): The point that is currently being processed by the algorithm.
        points_list (list): The list of all points already examined by the algorithm.
    """

    def __init__(self, learning_rate: float, halt_magnitude: float, max_number_of_iterations: int):
        """
        Initializes a GradientDescentSolver object.

        Parameters:
            learning_rate (float): The learning rate or step size of the optimizer.
            halt_magnitude (float): The magnitude of the gradient at which the algorithm stops.
            max_number_of_iterations (int): The maximum iterations the algorithm may reach.
        """
        self._learning_rate = learning_rate
        self._halt = halt_magnitude
        self._max_number_of_iterations = max_number_of_iterations
        self._current_point = None
        self._points_list = None

    def get_parameters(self) -> Dict[str, Union[float, int]]:
        """
        Returns a dict with optimizer's hyperparameters.

        Returns:
            dict: A dict containing hyperparameters.
        """
        return {"learning_rate": self._learning_rate,
                "halt_magnitude": self._halt,
                "max_number_of_iterations": self._max_number_of_iterations}

    def solve(self, function_grad: Callable[[List[float]], List[float]],
              starting_point: List[float]) -> Tuple[List[float], List[List[float]]]:
        """
        Performs the gradient descent algorithm.

        Parameters:
            function_grad (callable): The gradient of the function that is being solved.
            starting_point (list): The starting point of the gradient descent algorithm.

        Returns:
            tuple: A tuple with the last processed point and a list of all processed points.
        """

        self._current_point = starting_point
        self._points_list = list()

        while (np.linalg.norm(np.array(function_grad(self._current_point))) > self._halt and
               len(self._points_list) < self._max_number_of_iterations):
            self._points_list.append(self._current_point)
            step = np.array(function_grad(self._current_point)) * self._learning_rate
            self._current_point = (np.array(self._current_point) - step).tolist()

        return self._current_point, self._points_list

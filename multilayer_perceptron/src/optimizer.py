from abc import ABC, abstractmethod
from .mlp_layer import MLPLayer
import numpy as np


class Optimizer(ABC):
    """
    An abstract base class for optimizers.
    """

    @abstractmethod
    def step(self, layer: MLPLayer) -> None:
        """
        Performs a step of optimization on the given layer.

        Parameters:
            layer (MLPLayer): The layer to optimize.
        """
        raise NotImplementedError


class SGDOptimizer(Optimizer):
    """
    A class that performs optimization using stochastic gradient descent.

    Attributes:
        learning_rate (float): The learning rate for the optimizer.
    """

    def __init__(self, learning_rate: float):
        """
        Initializes the optimizer with the given learning rate.

        Parameters:
            learning_rate (float): The learning rate for the optimizer.
        """
        self._learning_rate = learning_rate

    def step(self, layer: MLPLayer) -> None:
        """
        Performs a step of optimization on the given layer.

        Parameters:
            layer (MLPLayer): The layer to optimize.
        """
        layer._weights -= self._learning_rate * layer._d_weights
        layer._biases -= self._learning_rate * layer._d_biases


class SGDMomentumOptimizer(Optimizer):
    """
    A class that performs optimization using stochastic gradient descent with momentum.

    Attributes:
        learning_rate (float): The learning rate for the optimizer.
        momentum (float): The momentum parameter for the optimizer
        velocity_weights (dict): Dictionary to store the velocity of weights for each layer.
        velocity_biases (dict): Dictionary to store the velocity of biases for each layer.
    """
    def __init__(self, learning_rate: float, momentum: float = 0.0):
        """
        Initializes the optimizer with the given learning rate and momentum.

        Parameters:
            learning_rate (float): The learning rate for the optimizer.
            momentum (float): The momentum parameter for the optimizer.
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity_weights = {}
        self.velocity_biases = {}

    def step(self, layer: MLPLayer) -> None:
        """
        Performs a step of optimization on the given layer.

        Parameters:
            layer (MLPLayer): The layer to optimize.
        """
        if id(layer) not in self.velocity_weights:
            self.velocity_weights[id(layer)] = np.zeros_like(layer._weights)
            self.velocity_biases[id(layer)] = np.zeros_like(layer._biases)

        self.velocity_weights[id(layer)] = (self.momentum * self.velocity_weights[id(layer)] -
                                            self.learning_rate * layer._d_weights)
        self.velocity_biases[id(layer)] = (self.momentum * self.velocity_biases[id(layer)] -
                                           self.learning_rate * layer._d_biases)

        layer._weights += self.velocity_weights[id(layer)]
        layer._biases += self.velocity_biases[id(layer)]

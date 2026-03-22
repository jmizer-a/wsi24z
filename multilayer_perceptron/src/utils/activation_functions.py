from abc import ABC, abstractmethod
import numpy as np


class ActivationFunction(ABC):
    """
    An abstract base class for activation functions.
    """

    @staticmethod
    @abstractmethod
    def __call__(x: np.ndarray) -> np.ndarray:
        """
        Returns the result of applying the activation function to the given input.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The result of applying the activation function to the input.
        """
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        """
        Returns the derivative of the activation function applied to the given input.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The derivative of the activation function applied to the input.
        """
        raise NotImplementedError


class ReLU(ActivationFunction):
    """
    A class that represents the rectified linear unit (ReLU) activation function.
    """

    @staticmethod
    def __call__(x: np.ndarray) -> np.ndarray:
        """
        Returns the result of applying the activation function to the given input.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The result of applying the activation function to the input.
        """
        return np.maximum(0, x)

    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        """
        Returns the derivative of the activation function applied to the given input.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The derivative of the activation function applied to the input.
        """
        return np.where(x > 0, 1, 0)


class Softmax(ActivationFunction):
    """
    A class that represents the softmax activation function.
    """

    @staticmethod
    def __call__(x: np.ndarray) -> np.ndarray:
        """
        Returns the result of applying the softmax function to the given input.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The result of applying the softmax function to the input.
        """
        # Zapobieganie przepływowi gradientu w przypadku dużych wartości
        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return probabilities

    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        """
        Computes the derivative of the softmax function.
        Note: This function is usually used with the cross-entropy loss, which simplifies the gradient.

        Parameters:
            x (np.ndarray): The input to the activation function.

        Returns:
            np.ndarray: The derivative of the softmax function applied to the input.
        """
        # Derivative of softmax is handled in combination with cross-entropy loss.
        # Here we return the softmax output as it is usually not computed explicitly.
        softmax_output = Softmax.__call__(x)
        return softmax_output * (1 - softmax_output)

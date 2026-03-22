import numpy as np
from .utils.activation_functions import ActivationFunction


class MLPLayer:
    """
    A class that represents a single layer in a multi-layer perceptron.

    Attributes:
        n_inputs (int): The number of inputs to the layer.
        n_neurons (int): The number of neurons in the layer.
        activation (ActivationFunction): The activation function to use.
        weights (np.ndarray): The weights of the layer.
        biases (np.ndarray): The biases of the layer.
        input (np.ndarray): The input to the layer.
        linear_output (np.ndarray): The linear output of the layer.
        d_weights (np.ndarray): The gradients of the weights.
        d_biases (np.ndarray): The gradients of the biases.
    """

    def __init__(
        self, n_inputs: int, n_neurons: int, activation: ActivationFunction
    ):
        """
        Initializes the MLPLayer.

        Parameters:
            n_inputs (int): The number of inputs to the layer.
            n_neurons (int): The number of neurons in the layer.
            activation (ActivationFunction): The activation function to use.
        """
        self._n_inputs = n_inputs
        self._n_neurons = n_neurons

        self._activation = activation

        self._weights = np.random.randn(n_inputs, n_neurons) * np.sqrt(2.0 / n_inputs)
        self._biases = np.zeros((1, n_neurons))

        self._input = None
        self._linear_output = None
        self._output = None

        self._d_weights = None
        self._d_biases = None

    def forward(self, input: np.ndarray) -> np.ndarray:
        """
        Performs the forward pass through the layer.

        Parameters:
            input (np.ndarray): The input to the layer.

        Returns:
            np.ndarray: The output of the layer.
        """
        if input.shape[1] != self._n_inputs:
            raise ValueError(
                f"Input shape {input.shape} does not match layer input size {self._n_inputs}"
            )

        self._input = input
        self._linear_output = np.dot(input, self._weights) + self._biases
        self._output = self._activation(self._linear_output)

        return self._output

    def backward(self, d_values: np.ndarray) -> np.ndarray:
        """
        Performs the backward pass through the layer.

        Parameters:
            d_values (np.ndarray): The gradients of the loss with respect to the output of the layer.

        Returns:
            np.ndarray: The gradients of the loss with respect to the input of the layer.
        """
        if self._output is None:
            raise ValueError("Forward pass must be called before backward pass")

        d_linear = d_values * self._activation.derivative(self._linear_output)

        batch_size = self._input.shape[0]
        self._d_weights = np.dot(self._input.T, d_linear) / batch_size  # Average over batch
        self._d_biases = np.sum(d_linear, axis=0, keepdims=True) / batch_size

        # Compute gradient with respect to input
        return np.dot(d_linear, self._weights.T)

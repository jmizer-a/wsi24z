import numpy as np
from .mlp_layer import MLPLayer
from .optimizer import Optimizer
from sklearn.utils import shuffle
from typing import Callable


class MLPNetwork:
    """
    A class that represents a multi-layer perceptron (MLP).

    Attributes:
        layers (list[MLPLayer]): List of layers in the network.
        optimizer (Optimizer): The optimizer for updating weights and biases.
    """

    def __init__(self, optimizer: Optimizer):
        """
        Initializes the MLPNetwork.

        Parameters:
            optimizer (Optimizer): The optimizer to use for weight updates.
        """
        self.layers = []
        self.optimizer = optimizer

    def add_layer(self, n_inputs: int, n_neurons: int, activation):
        """
        Adds a layer to the network.

        Parameters:
            n_inputs (int): The number of inputs to the layer.
            n_neurons (int): The number of neurons in the layer.
            activation (ActivationFunction): The activation function to use.
        """
        if len(self.layers) > 0:
            n_inputs = self.layers[
                -1
            ]._n_neurons  # Use output size of the last layer as input size
        self.layers.append(MLPLayer(n_inputs, n_neurons, activation))

    def forward(self, input: np.ndarray) -> np.ndarray:
        """
        Performs the forward pass through the entire network.

        Parameters:
            input (np.ndarray): The input to the network.

        Returns:
            np.ndarray: The output of the network.
        """
        for layer in self.layers:
            input = layer.forward(input)
        return input

    def backward(self, d_loss: np.ndarray):
        """
        Performs the backward pass through the entire network.

        Parameters:
            d_loss (np.ndarray): The gradients of the loss with respect to the output of the network.
        """
        for layer in reversed(self.layers):
            d_loss = layer.backward(d_loss)

    def train_step(self, input: np.ndarray, target: np.ndarray, loss_function):
        """
        Performs a single training step.

        Parameters:
            input (np.ndarray): The input data.
            target (np.ndarray): The target labels.
            loss_function: The loss function to compute gradients.

        Returns:
            float: The loss value for the current step.
        """
        # Forward pass
        output = self.forward(input)

        # Compute loss
        loss, d_loss = loss_function(output, target)

        # Backward pass
        self.backward(d_loss)

        # Update weights and biases using the optimizer
        for layer in self.layers:
            self.optimizer.step(layer)

        return loss

    def validate(self, X_val, y_val, loss_function):
        """
        Validates the network on the given data.

        Parameters:
            X_val (np.ndarray): The input data.
            y_val (np.ndarray): The target labels.
            loss_function: The loss function to compute the loss.

        Returns:
            float: The loss value on the validation set.
        """
        output = self.forward(X_val)
        loss, _ = loss_function(output, y_val)
        return loss

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              loss_function: Callable[[np.ndarray, np.ndarray], tuple],
              batch_size: int, *,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              n_epochs: int = None, epsilon: float = 2e-2) -> int:
        """
        Trains the network on the given data. When n_epochs is None, training continues until
        the difference between consecutive validation losses is smaller than epsilon for 5
        consecutive times.

        Parameters:
            X_train (np.ndarray): The input data.
            y_train (np.ndarray): The target labels.
            loss_function: The loss function to compute gradients.
            batch_size (int): The batch size to use.
            X_val (np.ndarray): The input data for validation.
            y_val (np.ndarray): The target labels for validation.
            n_epochs (int): The number of epochs to train.
            epsilon (float): The threshold for considering validation loss as converged.

        Returns:
            int: The number of epochs trained.
        """
        if (X_val is None or y_val is None) and n_epochs is None:
            raise ValueError("Either n_epochs or validation data must be provided")

        if X_val is not None and y_val is not None and n_epochs is not None:
            raise ValueError("Provide either n_epochs or validation data, not both")

        if n_epochs is None:
            epochs = 0
            stable_count = 0
            previous_loss = None

            best_loss = np.inf
            best_weights = [layer._weights.copy() for layer in self.layers]
            best_biases = [layer._biases.copy() for layer in self.layers]

            while stable_count < 5:
                epochs += 1
                X_train_shuffled, y_train_shuffled = shuffle(X_train, y_train)

                for i in range(0, len(X_train_shuffled), batch_size):
                    self.train_step(X_train_shuffled[i: i + batch_size],
                                    y_train_shuffled[i: i + batch_size], loss_function)

                current_loss = self.validate(X_val, y_val, loss_function)

                if current_loss < best_loss:
                    best_loss = current_loss
                    best_weights = [layer._weights.copy() for layer in self.layers]
                    best_biases = [layer._biases.copy() for layer in self.layers]

                if previous_loss is not None:
                    if abs(current_loss - previous_loss) < epsilon:
                        stable_count += 1
                    else:
                        stable_count = 0

                previous_loss = current_loss

            for i, layer in enumerate(self.layers):
                layer._weights = best_weights[i]
                layer._biases = best_biases[i]

            return epochs

        for _ in range(n_epochs):
            X_train_shuffled, y_train_shuffled = shuffle(X_train, y_train)
            for i in range(0, len(X_train_shuffled), batch_size):
                self.train_step(X_train_shuffled[i: i + batch_size],
                                y_train_shuffled[i: i + batch_size], loss_function)
        return n_epochs

    def get_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Get the predictions of the network on the given data.

        Parameters:
            X (np.ndarray): The input data.

        Returns:
            np.ndarray: The predicted labels.
        """
        return np.argmax(self.forward(X), axis=1)

    def get_accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Computes the accuracy of the network on the given data.

        Parameters:
            X (np.ndarray): The input data.
            y (np.ndarray): The target labels.

        Returns:
            float: The accuracy of the network.
        """
        y_pred = self.get_predictions(X)
        return np.mean(y_pred == np.argmax(y, axis=1))

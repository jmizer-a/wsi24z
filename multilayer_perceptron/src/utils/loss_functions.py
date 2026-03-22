import numpy as np


def categorical_crossentropy(y_pred: np.ndarray, y_true: np.ndarray) -> tuple:
    """
    Computes the categorical crossentropy loss and its gradient.

    Parameters:
        y_pred (np.ndarray): Predicted probabilities (output of the network).
        y_true (np.ndarray): True labels (one-hot encoded).

    Returns:
        tuple: Loss value and gradient of the loss with respect to y_pred.
    """
    epsilon = 1e-15  # Avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    # Compute the loss
    loss = -np.sum(y_true * np.log(y_pred), axis=1).mean()

    # Compute the gradient
    gradient = y_pred - y_true

    return loss, gradient

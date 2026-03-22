from math import exp
from typing import List


def f(x: List[float]) -> float:
    """
    The function f(x), where x is a one element vector.

    Parameters:
        x (list): A one element list containing the value of x1.

    Returns:
        float: The result of f([x1]).
    """

    return 0.5 * x[0]**4 + x[0]


def g(x: List[float]) -> float:
    """
    The function g(x), where x is a two element vector.

    Parameters:
        x (list): A two element list containing the values of x1 and x2.

    Returns:
        float: The result of g([x1, x2]).
    """

    x1, x2 = x[0], x[1]

    term1 = 0.6 * exp(-x1**2 - (x2 + 1)**2)
    term2 = 0.4 * exp(-(x1 - 1.75)**2 - (x2 + 2)**2)

    return 1 - term1 - term2


def grad_f(x: List[float]) -> List[float]:
    """
    The gradient of the function f(x).

    Parameters:
        x (list): A one element list containing the value of x1.

    Returns:
        list: The value of the gradient of f(x) calculated at [x1].
    """

    return [2 * x[0]**3 + 1]


def grad_g(x: List[float]) -> List[float]:
    """
    The gradient of the function g(x).

    Parameters:
        x (list): A two element list containing the values of x1 and x2.

    Returns:
        list: The value of the gradient of g(x) calculated at [x1, x2].
    """

    x1, x2 = x[0], x[1]

    grad_g1 = 1.2 * x1 * exp(-x1**2 - (x2 + 1)**2) + \
        0.8 * (x1 - 1.75) * exp(-(x1 - 1.75)**2 - (x2 + 2)**2)

    grad_g2 = 1.2 * (x2 + 1) * exp(-x1**2 - (x2 + 1)**2) + \
        0.8 * (x2 + 2) * exp(-(x1 - 1.75)**2 - (x2 + 2)**2)

    return [grad_g1, grad_g2]

import pandas as pd
from src.id3_solver import ID3Solver
from typing import Tuple
import matplotlib.pyplot as plt
from copy import deepcopy
from numpy import arange


binary_thresholds = {
                     "age": 35,
                     "height": 170,
                     "weight": 80.0,
                     "ap_hi": 130.0,
                     "ap_lo": 65.0
                     }


def parse_cardio_data(data: pd.DataFrame) -> None:
    """
    Parses the cardio data in accordance with the binary_thresholds.

    Parameters:
        data (pd.DataFrame): The data to parse.

    """
    for attribute in binary_thresholds.keys():
        data[attribute] = (data[attribute] >= binary_thresholds.get(attribute)).astype(int)


def split_data(data: pd.DataFrame, random_state: int) -> Tuple[pd.DataFrame]:
    """
    Splits the data into training, validation and test sets.

    Parameters:
        data (pd.DataFrame): The data to split.
        random_state (int): The random state for the split.

    Returns:
        Tuple[pd.DataFrame]: The training, validation and test sets.

    """
    train = data.sample(frac=0.6, random_state=random_state)
    data = data.drop(train.index)
    validation = data.sample(frac=0.75, random_state=random_state)
    test = data.drop(validation.index)
    return train, validation, test


def test_max_depth(train_data: pd.DataFrame, validate_data: pd.DataFrame, depths: list) -> dict:
    """
    Tests the ID3 solver with different max depths.

    Parameters:
        train_data (pd.DataFrame): The training data.
        validate_data (pd.DataFrame): The validation data.
        max_depths (list): The max depths to test.

    Returns:
        dict: A dictionary of accuracies for each max depth.

    """
    accuracies = dict()

    original_train_data = deepcopy(train_data)
    original_validate_data = deepcopy(validate_data)

    for max_depth in depths:
        train_data = deepcopy(original_train_data)
        validate_data = deepcopy(original_validate_data)
        solver = ID3Solver(max_depth)
        target = train_data.pop("cardio")
        solver.fit(train_data, target)
        results = solver.predict(validate_data)
        validate_data["cardio"].tolist()
        correct = sum(1 for a, p in zip(validate_data["cardio"].tolist(), results) if a == p)
        accuracies[max_depth] = correct / len(results)

        print(f"Done testing {max_depth}. ")

    return accuracies


def plot_accuracies(file_name: str, accuracies: dict) -> None:
    """
    Plots the accuracies of the ID3 solver.

    Parameters:
        file_name (str): The name of the file to save the plot.
        accuracies (dict): The accuracies to plot.

    """
    plt.plot(accuracies.keys(), accuracies.values())
    plt.xticks(arange(0, 16, 1))
    plt.grid(True)
    plt.xlabel("Max Depth")
    plt.ylabel("Accuracy")
    plt.savefig(file_name)


def main():
    df = pd.read_csv("src/cardio_train.csv", sep=';')
    parse_cardio_data(df)
    df.pop("id")
    train_data, validate_data, test_data = split_data(df, 2)
    max_depths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    accuracies = test_max_depth(train_data, validate_data, max_depths)
    plot_accuracies("accuracies.png", accuracies)

    best_depth = max(accuracies, key=accuracies.get)
    test_solver = ID3Solver(best_depth)

    target = train_data.pop("cardio")
    test_solver.fit(train_data, target)
    results = test_solver.predict(test_data)
    correct = sum(1 for a, p in zip(test_data["cardio"].tolist(), results) if a == p)
    print(f"\nTest data prediction accuracy: {correct / len(results)} for depth {best_depth}. \n")


if __name__ == "__main__":
    main()

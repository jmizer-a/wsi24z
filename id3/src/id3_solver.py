from __future__ import annotations
from .solver import Solver
import pandas as pd
from math import log
from typing import Any, List


class Node:
    """
        A class that represents a node of an ID3 decision tree.

        Attributes:
            feature (str): The feature that the node splits the data down with.
            class_label (Any): Stores the majority class in any node.
            children (dict): The dictionary containing the nodes children.
            is_leaf (bool): A flag that represents whether the node is a leaf or not.
    """
    def __init__(self, feature: str = None, class_label: Any = None):
        """
        Initalizes the node.

        Parameters:
            feature (str): The feature that the node splits the data down with.
            class_label (Any): In leaf nodes, the class of the node.
        """
        self._feature = feature
        self._class_label = class_label
        self._children = dict()
        self.is_leaf = False

    def get_feature(self) -> str:
        """
        Returns the feature of the node.

        Returns:
            str: The node's feature.
        """
        return self._feature

    def set_feature(self, new_feature: str) -> None:
        """
        Sets the feature of the node.

        Parameters:
            new_feature (str):
        """
        self._feature = new_feature

    def get_class_label(self) -> Any:
        """
        Returns the class_label of the node.

        Returns:
            str: The node's class_label.
        """
        return self._class_label

    def set_class_label(self, new_label: Any) -> None:
        """
        Sets the class_label of the node.

        Parameters:
            new_label (Any): The new class label.
        """
        self._class_label = new_label

    def add_child(self, child: Node, value: Any) -> None:
        """
        Adds a child to the node.

        Parameters:
            child (Node): The child node.
            value (Any): The value of the feature that leads to the child node.
        """
        self._children[value] = child

    def get_child(self, value: Any) -> Node:
        """
        Returns the child node that corresponds to the given value.

        Parameters:
            value (Any): The value of the feature that leads to the child node.

        Returns:
            Node: The child node.
        """
        return self._children[value]

    def get_children(self) -> dict:
        """
        Returns the children of the node.

        Returns:
            dict: The children of the node.
        """
        return self._children


class ID3Solver(Solver):
    """
    A class that represents an ID3 decision tree solver.

    Attributes:
        root (Node): The root node of the decision tree.
        max_depth (int): The maximum depth of the tree.
        target_column (str): The name of the target column.
        data (pd.DataFrame): The data that the solver was trained on.
        features (list): The features of the data.
    """
    def __init__(self, max_depth: int = 2):
        """
        Initializes the solver.

        Parameters:
            max_depth (int): The maximum depth of the tree.
        """
        self._root = None
        self._max_depth = max_depth
        self._target_column = None
        self._data = None
        self._features = None

    def get_parameters(self) -> dict:
        """
        Returns a dictionary of hyperparameters.

        Returns:
            dict: A dictionary of hyperparameters.
        """
        return {"max_depth": self._max_depth}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Fits the solver to the given data.

        Parameters:
            X (pd.DataFrame): The dataset without the class attribute.
            y (pd.Series): The class attribute for each sample from X.
        """
        self._target_column = y.name
        self._data = pd.concat([X, y], axis=1)
        self._features = list(X.columns)

        self._root = Node()
        self._id3(self._root, self._max_depth, self._data, self._features)

    def predict(self, X: pd.DataFrame) -> List[Any]:
        """
        Returns predicted class for each row of X.

        Parameters:
            X (pd.DataFrame): The dataset to perform predictions on.
        """
        predictions = []

        for _, row in X.iterrows():
            node = self._root

            while not node.is_leaf:
                feature = node.get_feature()
                value = row[feature]

                if value in node.get_children():
                    node = node.get_child(value)
                else:
                    predictions.append(node.get_class_label())
                    break

            else:
                predictions.append(node.get_class_label())

        return predictions

    def _get_entropy(self, data: pd.DataFrame) -> float:
        """
        Calculates the entropy of the given data.

        Parameters:
            data (pd.DataFrame): The data to calculate the entropy of.

        Returns:
            float: The entropy of the data.
        """
        total_rows = len(data)
        target_values = data[self._target_column].unique()

        entropy = 0.0

        for value in target_values:
            value_count = len(data[data[self._target_column] == value])
            proportion = value_count / total_rows
            entropy -= proportion * log(proportion) if proportion != 0 else 0

        return entropy

    def _get_inf_gain(self, data: pd.DataFrame, feature: str) -> float:
        """
        Calculates the information gain of the given feature.

        Parameters:
            data (pd.DataFrame): The data to calculate the information gain of.
            feature (str): The feature to calculate the information gain of.

        Returns:
            float: The information gain of the feature.
        """
        unique_values = data[feature].unique()

        inf = 0.0

        for value in unique_values:
            subset = data[data[feature] == value]
            proportion = len(subset) / len(data)
            inf += proportion * self._get_entropy(subset)

        return self._get_entropy(data) - inf

    def _id3(self, node: Node, depth: int, data: pd.DataFrame, features: list) -> None:
        """
        Recursively builds the ID3 decision tree.

        Parameters:
            node (Node): The current node.
            depth (int): The depth of the tree.
            data (pd.DataFrame): The data to build the tree on.
            features (list): The features of the data.
        """
        target_values = data[self._target_column].unique()

        node.set_class_label(data[self._target_column].mode()[0])

        if len(target_values) == 1:
            node.is_leaf = True
            return

        if depth == 0 or not features:
            node.is_leaf = True
            return

        best_feature = max(features, key=lambda f: self._get_inf_gain(data, f))
        node.set_feature(best_feature)

        features = [f for f in features if f != best_feature]

        for value in data[best_feature].unique():
            child_node = Node()
            subset = data[data[best_feature] == value]

            if subset.empty:
                child_node.is_leaf = True
                child_node.set_class_label(data[self._target_column].mode()[0])
            else:
                self._id3(child_node, depth - 1, subset, features)

            node.add_child(child_node, value)

from .solver import Solver
from typing import List, Callable, Union, Tuple
from random import uniform, shuffle, randint
import numpy as np


class GeneticSolver(Solver):
    """
    A solver class implementing a genetic algorithm for optimization problems.

    Attributes:
        t_max (int): The maximum number of iterations.
        pm (float): The mutation probability for altering individual bits.
        _population (list): The current population of individuals.
    """

    def __init__(self, t_max: int, pm: float):
        """
        Initializes a GeneticSolver object.

        Parameters:
            t_max (int): The maximum number of iterations.
            pm (float): The mutation probability for altering individual bits.
        """
        self._t_max = t_max
        self._pm = pm
        self._population = list()

    def get_parameters(self) -> dict:
        """
        Returns a dictionary of the genetic algorithm's hyperparameters.

        Returns:
            dict: A dictionary containing 't_max' and 'pm'.
        """
        return {"t_max": self._t_max, "pm": self._pm}

    def solve(self, population: List[List[int]],
              ev_function: Callable[[Union[List[int], List[List[int]]]], float]
              ) -> Tuple[Tuple[List[int], float], List[List[int]], List[List[List[int]]]]:
        """
        Runs the genetic algorithm to find an optimal solution.

        Parameters:
            population (list): A list representing the initial population of individuals.
            ev_function (callable): A function that evaluates fitness of a specimen or population.

        Returns:
            tuple: A tuple containing the best specimen, final population.
        """
        self._population = population

        best_x, best_ev = self.find_best(self._population, ev_function)

        for _ in range(self._t_max):
            self._population, unselected = self.select(self._population, ev_function)
            self._population = self.crossover(self._population)
            self._population.extend(unselected)
            self._population = self.mutate(self._population)

            curr_best_x, curr_best_ev = self.find_best(self._population, ev_function)

            if curr_best_ev > best_ev:
                best_ev = curr_best_ev
                best_x = curr_best_x

        return (best_x, best_ev), self._population

    def mutate(self, population: List[List[int]]) -> List[List[int]]:
        """
        Applies mutation to the population based on the mutation probability.

        Parameters:
            population (list): The current population of individuals.

        Returns:
            list: The mutated population.
        """
        return [
            [1 - bit if self._pm > uniform(0, 1) else bit for bit in specimen]
            for specimen in population
            ]

    def select(self, population: List[List[int]],
               ev_function: Callable[[Union[List[int], List[List[int]]]], float]
               ) -> Tuple[List[List[int]]]:
        """
        Selects individuals from the population based on their fitness.

        Parameters:
            population (list): The current population of individuals.
            ev_function (callable): The evaluation function used to assess fitness.

        Returns:
            tuple: A tuple containing the selected individuals and the unselected individuals.
        """
        selected = list()
        n_selected = list()

        values = [ev_function(specimen) for specimen in population]
        q_min, q_max = min(values), max(values)

        ev_sum = np.sum([(ev_function(specimen) - q_min) / (q_max - q_min)
                         for specimen in population])
        population_w_p = [(specimen, ((ev_function(specimen) - q_min) / (q_max - q_min)) / ev_sum)
                          for specimen in population]
        for specimen_w_p in population_w_p:
            if specimen_w_p[1] > uniform(0, 1):
                selected.append(specimen_w_p[0])
            else:
                n_selected.append(specimen_w_p[0])
        return selected, n_selected

    def crossover(self, population: List[List[int]]) -> List[List[int]]:
        """
        Performs crossover between pairs of individuals to generate offspring.

        Parameters:
            population (list): The current population of individuals.

        Returns:
            list: The population after crossover.
        """

        population_a_c = list()
        shuffled = population
        shuffle(shuffled)

        unpaired = None
        if len(shuffled) % 2 != 0:
            unpaired = shuffled.pop()

        pairs = [(shuffled[i], shuffled[i + 1]) for i in range(0, len(shuffled) - 1, 2)]

        for pair in pairs:
            c_point = randint(1, len(pair[0]) - 1)
            new_individual_1 = pair[0][:c_point] + pair[1][c_point:]
            new_individual_2 = pair[1][:c_point] + pair[0][c_point:]
            population_a_c.extend([new_individual_1, new_individual_2])

        if unpaired:
            population_a_c.append(unpaired)

        return population_a_c

    def find_best(self, population: List[List[int]],
                  ev_function: Callable[[Union[List[int], List[List[int]]]], float]
                  ) -> Tuple[List[int], float]:
        """
        Finds the best individual in the population based on fitness.

        Parameters:
            population (list): The current population of individuals.
            ev_function (callable): The evaluation function used to assess fitness.

        Returns:
            tuple: The best individual and its fitness value.
        """

        best_specimen = None
        best_value = float('-inf')

        for specimen in population:
            if ev_function(specimen) > best_value:
                best_value = ev_function(specimen)
                best_specimen = specimen

        return best_specimen, best_value

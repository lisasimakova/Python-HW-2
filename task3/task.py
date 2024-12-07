import numpy as np


class Solution:
    def __init__(self, particular_solution, null_space_basis):
        self._particular_solution = particular_solution
        self._null_space_basis = null_space_basis

    @property
    def is_single(self):
        return self._null_space_basis.size == 0

    @property
    def fd(self):
        return self._null_space_basis.shape[1]

    @property
    def solutions(self):
        if self._null_space_basis.size == 0:
            return lambda x: self._particular_solution

        def generate_solutions(params):
            params = np.asarray(params)

            if params.shape[-1] != self.fd:
                raise ValueError

            reshaped_params = params.reshape(-1, self.fd)
            generated_solutions = (
                self._particular_solution +
                np.dot(reshaped_params, self._null_space_basis.T)
            )
            return generated_solutions.reshape(*params.shape[:-1], -1)

        return generate_solutions


def forward_elimination(equations):
    n, m_plus_1 = equations.shape
    m = m_plus_1 - 1

    for i in range(min(n, m)):
        pivot_row = np.argmax(np.abs(equations[i:, i])) + i
        if np.isclose(equations[pivot_row, i], 0):
            continue
        if pivot_row != i:
            equations[[i, pivot_row]] = equations[[pivot_row, i]]
        equations[i] /= equations[i, i]

        for j in range(i + 1, n):
            equations[j] -= equations[j, i] * equations[i]

    return equations


def backward_elimination(equations):
    n, m_plus_1 = equations.shape
    m = m_plus_1 - 1

    for i in range(min(n, m) - 1, -1, -1):
        if np.isclose(equations[i, i], 0):
            continue

        for j in range(i):
            equations[j] -= equations[j, i] * equations[i]

    return equations


def extract_rank(equations):
    return np.sum(~np.isclose(equations[:, :-1], 0).all(axis=1))


def check_inconsistencies(equations, rank):
    return any(~np.isclose(equations[rank:, -1], 0))


def extract_solution(equations, rank, m):
    particular_solution = np.zeros(m)

    for i in range(rank):
        if i < m:
            particular_solution[i] = equations[i, -1]

    return particular_solution


def compute_null_space(equations, rank, m):
    null_space_basis = []
    free_indices = [j for j in range(m) if all(np.isclose(equations[:, j], 0))]

    for free_index in free_indices:
        null_vector = np.zeros(m)
        null_vector[free_index] = 1
        for i in range(rank):
            null_vector[i] = -equations[i, free_index]
        null_space_basis.append(null_vector)

    return np.array(
        null_space_basis).T if null_space_basis else np.zeros((m, 0))


def gauss(equations):
    equations = np.asarray(equations, dtype=float)
    n, m_plus_1 = equations.shape
    m = m_plus_1 - 1

    equations = forward_elimination(equations)
    equations = backward_elimination(equations)

    rank = extract_rank(equations)
    if check_inconsistencies(equations, rank):
        return None

    particular_solution = extract_solution(equations, rank, m)
    null_space_basis = compute_null_space(equations, rank, m)

    return Solution(particular_solution, null_space_basis)

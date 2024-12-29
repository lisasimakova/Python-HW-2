import numpy as np


def mat_mult_mod(A, B, divider):
    return np.dot(A, B) % divider


def mat_pow_mod(M, power, divider):
    result = np.eye(M.shape[0], dtype=int)
    base = M
    while power > 0:
        if power % 2 == 1:
            result = mat_mult_mod(result, base, divider)
        base = mat_mult_mod(base, base, divider)
        power //= 2
    return result


def mod_seq_multi(seed, coefs, pos, divider):
    a = seed.shape
    seed = seed.reshape(-1, seed.shape[seed.ndim - 1])
    coefs = coefs.reshape(-1, seed.shape[seed.ndim - 1])
    size = coefs.shape[1]

    T_matrices = np.zeros((coefs.shape[0], size, size), dtype=int)

    T_matrices[:, 0, :] = coefs

    for i in range(1, size):
        T_matrices[:, i, i - 1] = 1

    T_n = np.array([mat_pow_mod(T_matrix, pos, divider)
                   for T_matrix in T_matrices])

    seed = np.array(seed, dtype=int) % divider

    if seed.shape == coefs.shape:
        seed = seed[:, :, np.newaxis] % divider
        result = np.matmul(T_n, seed) % divider
        result = np.squeeze(result)

    elif seed.ndim == 2:
        seed = seed.T % divider
        result = np.dot(T_n, seed) % divider
        result = result.T

    # Возвращаем последний элемент для каждой последовательности
    if result.ndim == 1:
        if len(a) == 2:
            return np.array([result[-1]]) #Исправила ошибку
        return result[-1]

    result = result[:, -1].flatten()

    return result

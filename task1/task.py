
import numpy as np

# Умножаем матрицу


def mat_mult_mod(A, B, divider):
    return np.dot(A, B) % divider

# Возводим матрицу в степень


def mat_pow_mod(M, power, divider):
    result = np.eye(M.shape[0], dtype=int)
    base = M
    while power > 0:
        if power % 2 == 1:
            result = mat_mult_mod(result, base, divider)
        base = mat_mult_mod(base, base, divider)
        power //= 2
    return result


def mod_seq(seed, coefs, pos, divider):
    size = len(seed)

    T = np.zeros((size, size), dtype=int)

    # Заполняем первую строку матрицы перехода
    T[0, :] = coefs

    # Заполняем остальные строки единичными сдвигами
    for i in range(1, size):
        T[i, i - 1] = 1

    # Возводим матрицу T в степень pos
    T_n = mat_pow_mod(T, pos, divider)
    seed = np.array(seed, dtype=int).reshape(-1, 1) % divider

    result = np.dot(T_n, seed) % divider

    # Берем нижний элемент в столбце.
    # Пример: https://habr.com/ru/companies/ruvds/articles/773566/

    return result[-1][0]

import numpy as np


def gcd_euclid_vectorized(pairs):
    assert pairs.shape[1] == 2
    assert pairs.dtype == np.uint64

    a, b = pairs[:, 0], pairs[:, 1]

    n = b != 0

    while np.any(n):
        a[n], b[n] = b[n], a[n] % b[n]
        n = b != 0

    return ' '.join(map(str, a))

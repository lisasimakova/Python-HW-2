import numpy as np


def mod_seq_many(pairs):
    assert pairs.shape[1] == 2
    assert pairs.dtype == np.uint64

    a, b = pairs[:, 0], pairs[:, 1]

    n = b != 0

    while np.any(n):
        a[n], b[n] = b[n], a[n] % b[n]
        n = b != 0

    return ' '.join(map(str, a))

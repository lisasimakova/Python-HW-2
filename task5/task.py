import numpy as np


def extended_bcast_add(arr1, arr2):
    ndim_arr1 = arr1.ndim
    ndim_arr2 = arr2.ndim
    if not arr1.size:
        return arr2
    if not arr2.size:
        return arr1
    if ndim_arr1 != ndim_arr2:
        if ndim_arr2 > ndim_arr1:

            num_axes_to_add = ndim_arr2 - ndim_arr1

            new_shape = (1,) * num_axes_to_add + arr1.shape
            arr1 = arr1.reshape(new_shape)
        else:

            num_axes_to_add = ndim_arr1 - ndim_arr2

            new_shape = (1,) * num_axes_to_add + arr2.shape
            arr2 = arr2.reshape(new_shape)

    shape1 = arr1.shape
    shape2 = arr2.shape

    if np.any(np.maximum(shape1, shape2) % np.minimum(shape1, shape2) != 0):
        raise ValueError

    result_shape = np.maximum(arr1.shape, arr2.shape)

    expanded_arr1 = np.tile(
        arr1,
        np.ceil(
            np.array(result_shape) /
            np.array(shape1)).astype(int))
    expanded_arr2 = np.tile(
        arr2,
        np.ceil(
            np.array(result_shape) /
            np.array(shape2)).astype(int))

    expanded_arr1 = expanded_arr1[tuple(
        slice(0, size) for size in result_shape)]
    expanded_arr2 = expanded_arr2[tuple(
        slice(0, size) for size in result_shape)]

    return expanded_arr1 + expanded_arr2

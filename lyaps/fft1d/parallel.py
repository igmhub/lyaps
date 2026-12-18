"""How the fft1d computations are run: worker pools and the data given to
each task. Nothing here changes a result; the computations themselves are
in averaging.py and covariance.py."""

from multiprocessing import get_all_start_methods, get_context

import numpy as np


# Read-only data shared by the tasks of a SharedPool: set in the parent
# before the pool forks (the workers inherit it without a copy), or by the
# pool initializer with other start methods.
SHARED = {}


def set_shared(shared):
    """Set the data shared by the tasks (pool initializer)."""
    SHARED.clear()
    SHARED.update(shared)


def call_with_shared(func, name, index, *args):
    """Run one task: func(*SHARED[name][index], *args)."""
    return func(*SHARED[name][index], *args)


class SharedPool:
    """Pool of number_worker processes sharing the read-only data `shared`
    (dict name -> list of argument tuples). Each task sends only an index
    into that data and its own small arguments, not a copy of the data.

    With the fork start method (where available) the workers inherit the
    data; other start methods pickle it once per worker. With one worker
    the tasks run in this process.
    """

    def __init__(self, number_worker, shared):
        set_shared(shared)
        if number_worker == 1:
            self.pool = None
        elif "fork" in get_all_start_methods():
            self.pool = get_context("fork").Pool(number_worker)
        else:
            self.pool = get_context().Pool(
                number_worker, initializer=set_shared, initargs=(shared,)
            )

    def run(self, func, name, params):
        """[func(*SHARED[name][index], *args) for (index, *args) in params],
        in order."""
        tasks = [(func, name, *param) for param in params]
        if self.pool is None:
            return [call_with_shared(*task) for task in tasks]
        return self.pool.starmap(call_with_shared, tasks)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        SHARED.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def run_per_redshift_bin(number_worker, func, p1d_table, nbins_z):
    """[func(p1d_table, izbin) for izbin in range(nbins_z)]: one task per
    redshift bin, the workers sharing the table."""
    with SharedPool(number_worker, {"p1d_table": [(p1d_table,)]}) as pool:
        return pool.run(func, "p1d_table", [(0, izbin) for izbin in range(nbins_z)])


def run_covariances(number_worker, p1d_groups, covariance_func, resample_func, boot_ids):
    """Covariance of each redshift bin and of each bootstrap resample, in one
    pool whose workers share p1d_groups (list of (weights, groups) per
    redshift bin).

    covariance_func(weights, groups): one task per redshift bin; skipped if None.
    resample_func(weights, groups, boot_id): one task per resample, boot_ids
    = list per redshift bin of the resamples' sub-forest indices; skipped if None.

    Returns (list per redshift bin of covariance_func results or None,
    list per redshift bin of the lists of resample_func results or None).
    """
    if covariance_func is None and resample_func is None:
        return None, None
    nbins_z = len(p1d_groups)
    output_cov = boot_cov = None
    with SharedPool(number_worker, {"p1d_groups": p1d_groups}) as pool:
        if covariance_func is not None:
            output_cov = pool.run(
                covariance_func, "p1d_groups", [(izbin,) for izbin in range(nbins_z)]
            )
        if resample_func is not None:
            params = [
                (izbin, boot_id) for izbin in range(nbins_z) for boot_id in boot_ids[izbin]
            ]
            output = pool.run(resample_func, "p1d_groups", params)
            del params
            boot_cov, start = [], 0
            for izbin in range(nbins_z):
                boot_cov.append(output[start : start + len(boot_ids[izbin])])
                start += len(boot_ids[izbin])
    return output_cov, boot_cov


# Maximal number of elements (rows x row_elements) of a block in run_in_blocks:
# 2**24 float64 = 128 MB
BLOCK_ELEMENTS = 2**24


def run_in_blocks(func, rows, row_elements):
    """func applied to blocks of rows, results concatenated along the first
    axis: bounds the memory of the arrays func builds (row_elements
    elements per row, at most BLOCK_ELEMENTS per block)."""
    block = max(1, BLOCK_ELEMENTS // row_elements)
    return np.concatenate(
        [func(rows[start : start + block]) for start in range(0, len(rows), block)]
    )

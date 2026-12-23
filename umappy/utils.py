import os
import time


class Timer:
    def __init__(self, message, verbose=False):
        self.message = message
        self.verbose = verbose

    def __enter__(self):
        if self.verbose:
            print("===>", self.message)
            self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        if self.verbose:
            print(f"   --> Time elapsed: {time.perf_counter() - self.start:.2f} seconds")


def n_threads(n_jobs):
    """scikit-learn convention: -1 = all cores, -2 = all but one, ..."""
    cpus = os.cpu_count() or 1
    if n_jobs is None:
        return 1
    if n_jobs < 0:
        return max(1, cpus + 1 + n_jobs)
    return max(1, int(n_jobs))

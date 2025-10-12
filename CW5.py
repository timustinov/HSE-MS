import math
from CW4_and_CW5_and_HW4 import hotwitz_horwitz_coef
from CW4_and_CW5_and_HW4 import (
    generate_exponential_numpy,
    generate_normal_numpy,
    generate_uniform_numpy,
)
import numpy as np

_COUNT: int = 1000


def horwitz_horwitz_ci(sample: np.ndarray, k, alpha=0.95):
    assert k < len(sample) // 2 - 1
    sample.sort()
    a_hat = sample[k]
    b_hat = sample[len(sample) - 1 - k]

    alpha = 1 - alpha

    ci_lower = np.mean(sample) - (b_hat - a_hat) * hotwitz_horwitz_coef(
        len(sample), alpha
    )
    ci_upper = np.mean(sample) + (b_hat - a_hat) * hotwitz_horwitz_coef(
        len(sample), alpha
    )
    return ci_lower, ci_upper


def process_k(generator, k: int, test_size: int = _COUNT) -> float:
    _TEST_RANGE: int = 1000
    ci_count: int = 0
    for _ in range(_TEST_RANGE):
        values = generator(test_size)
        ci_lower, ci_upper = horwitz_horwitz_ci(values, k)
        if ci_lower < 0 and ci_upper > 0:
            ci_count += 1
    return ci_count / _TEST_RANGE


def find_k(generator, test_size: int = _COUNT):
    optimal_k = 0
    _ALPHA: float = 0.95
    optimal_delta: float = 1.0
    for k in range(test_size // 2 - 1):
        delta = process_k(generator, k, test_size)
        if abs(_ALPHA - delta) < optimal_delta:
            optimal_delta = abs(_ALPHA - delta)
            optimal_k = k

    return optimal_k, optimal_delta


if __name__ == "__main__":
    print(find_k(generate_uniform_numpy))
    print(find_k(generate_normal_numpy))
    print(find_k(generate_exponential_numpy))

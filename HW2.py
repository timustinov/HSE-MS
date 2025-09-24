import random
import matplotlib.pyplot as plt
from CW2 import (
    get_expected_value,
    get_median,
    get_second_moment,
    get_quantile,
    get_variance,
)

_DEFAULT_QUANTILE: float = 0.01
_DEFAULT_DISTRIBUTION_LOG_MAX_SIZE: int = 5
_DEFAULT_TEST_SIZE: int = 1000


def generate_distribution(size: int) -> list[float]:
    result = [random.random() * 2 - 1 for _ in range(size)]
    result.sort()

    return result


def _get_quantile(distribution: list[float]) -> float:
    return get_quantile(distribution, _DEFAULT_QUANTILE)


def generate_plot(distribution_sizes: list[int], plot_name: str, function):
    variances_list: list[float] = list()
    moment_list: list[float] = list()
    for size in distribution_sizes:
        result_list: list[float] = list()
        for _ in range(_DEFAULT_TEST_SIZE):
            distribution = generate_distribution(size)
            result_list.append(function(distribution))
        variances_list.append(get_variance(result_list))
        moment_list.append(get_second_moment(result_list))
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(distribution_sizes, variances_list, label=f"{plot_name} variance")
    ax.plot(distribution_sizes, moment_list, label=f"{plot_name} second moment")
    plt.xscale("log")
    plt.legend(loc="best", fontsize="medium", frameon=True, ncol=1)
    ax.set_title(plot_name)


sizes = [10**x for x in range(1, _DEFAULT_DISTRIBUTION_LOG_MAX_SIZE)]

if __name__ == "__main__":
    generate_plot(sizes, "median", get_median)
    generate_plot(sizes, "expected value", get_expected_value)

    """
    Понятно, что итоговый график будет стремиться на `+inf` к мат.ожиданию, 
    если считать второй начальный момент. Это немного плохо, т.к. сложно наблюдать сходимость случайной величины
    """
    generate_plot(sizes, "variance", get_variance)
    generate_plot(sizes, f"quantile = {_DEFAULT_QUANTILE}", _get_quantile)
    plt.show()

import random
import math
import matplotlib.pyplot as plt
import scipy.stats

_DEFAULT_DISTRIBUTION_SIZE: int = 1000
_DEFAULT_QUANTILE: float = 0.01
_DEFAULT_DISTRIBUTION_LOG_MAX_SIZE: int = 5


def generate_distribution(count: int) -> list[float]:
    result = [random.random() for _ in range(count)]
    result.sort()
    return result


def get_quantile(distribution: list[float], quant: float) -> float:
    assert 0 <= quant < 1
    return distribution[math.floor(len(distribution) * quant)]


def get_median(distribution: list[float]) -> float:
    distribution_size: int = len(distribution)
    assert distribution_size > 0
    if distribution_size % 2 == 1:
        return distribution[distribution_size // 2]
    else:
        return (
            distribution[distribution_size // 2]
            + distribution[distribution_size // 2 - 1]
        ) / 2


def get_expected_value(distribution: list[float]) -> float:
    distribution_size: int = len(distribution)
    expected_value: float = 0
    for x in distribution:
        expected_value += x
    return expected_value / distribution_size


def get_variance(distribution: list[float]) -> float:
    expected_value = get_expected_value(distribution)
    variance: float = 0
    for x in distribution:
        variance += (x - expected_value) ** 2
    return variance / len(distribution)


def get_second_moment(distribution: list[float]) -> float:
    moment: float = 0
    for x in distribution:
        moment += x**2
    return moment / len(distribution)


def get_statistics(distribution: list[float]) -> list[float]:
    return [
        get_variance(distribution),
        get_quantile(distribution, _DEFAULT_QUANTILE),
        get_median(distribution),
        get_expected_value(distribution),
    ]


if __name__ == "__main__":
    _distribution = generate_distribution(_DEFAULT_DISTRIBUTION_SIZE)
    _distribution.sort()
    print(f"Distribution size = {_DEFAULT_DISTRIBUTION_SIZE}")
    print(
        f"Quantile {_DEFAULT_QUANTILE} = {get_quantile(_distribution, _DEFAULT_QUANTILE)}"
    )
    print(f"Median = {get_median(_distribution)}")
    print(f"Expected value = {get_expected_value(_distribution)}")
    print(f"Variance = {get_variance(_distribution)}")

    fig, ax = plt.subplots(layout="constrained")

    sizes: list[int] = [x for x in range(1, _DEFAULT_DISTRIBUTION_LOG_MAX_SIZE + 1)]
    variance_variances: list[float] = list()
    expected_value_variances: list[float] = list()
    median_variances: list[float] = list()
    quantile_variances: list[float] = list()
    moment_variances: list[float] = list()

    for log_size in sizes:
        size = 10**log_size
        variances = list()
        expected_values = list()
        medians = list()
        quantiles = list()

        for _ in range(_DEFAULT_DISTRIBUTION_SIZE):
            _distribution = generate_distribution(size)

            variances.append(get_variance(_distribution))
            expected_values.append(get_expected_value(_distribution))
            medians.append(get_median(_distribution))
            quantiles.append(get_quantile(_distribution, _DEFAULT_QUANTILE))

        variance_variances.append(scipy.stats.variation(variances))
        expected_value_variances.append(get_variance(expected_values))
        median_variances.append(get_variance(medians))
        quantile_variances.append(get_variance(quantiles))

    l1 = ax.plot(sizes, median_variances, label="median")
    l2 = ax.plot(sizes, expected_value_variances, label="expected value")
    l3 = ax.plot(sizes, variance_variances, label="variance")
    l4 = ax.plot(sizes, quantile_variances, label=f"quantile {_DEFAULT_QUANTILE}")

    plt.legend(loc="best", fontsize="medium", frameon=True, ncol=1)

    ax.set_title("Plot")
    plt.show()

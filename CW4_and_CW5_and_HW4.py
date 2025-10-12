import math
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

_COUNT: int = 100
_ALPHA: float = 0.95


def generate_uniform_numpy(n: int = _COUNT):
    return np.random.uniform(-math.sqrt(3), math.sqrt(3), n)


def generate_normal_numpy(n: int = _COUNT):
    return np.random.normal(0, 1, n)


def generate_exponential_numpy(n: int = _COUNT):
    return (np.random.exponential(scale=1.0, size=_COUNT)) - 1


def asymptotic_ci(sample: np.ndarray, alpha: float = _ALPHA) -> tuple[float, float]:
    alpha = 1 - alpha
    sample_mean = np.mean(sample)
    sample_std = np.std(sample, ddof=1)
    z_alpha = stats.norm.ppf(1 - alpha / 2)

    margin_of_error = z_alpha * sample_std / np.sqrt(len(sample))
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error
    return ci_lower, ci_upper


def student_ci(sample: np.ndarray, alpha: float = _ALPHA) -> tuple[float, float]:
    alpha = 1 - alpha
    sample_mean = np.mean(sample)
    sample_std = np.std(sample, ddof=1)
    t_alpha = stats.t.ppf(1 - alpha / 2, df=(len(sample) - 1))
    margin_of_error = t_alpha * sample_std / np.sqrt(len(sample))
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error
    return ci_lower, ci_upper


def hotwitz_horwitz_coef(sample_size: int, alpha: float = _ALPHA) -> float:
    assert sample_size >= 3
    return math.sqrt(-(math.log((1 - alpha) / 4)) / (2 * sample_size)) - 1 / (
        6 * sample_size
    )


def horwitz_horwitz_ci(sample, alpha=0.95):
    a_hat = np.min(sample)
    b_hat = np.max(sample)

    alpha = 1 - alpha

    ci_lower = np.mean(sample) - (b_hat - a_hat) * hotwitz_horwitz_coef(
        len(sample), alpha
    )
    ci_upper = np.mean(sample) + (b_hat - a_hat) * hotwitz_horwitz_coef(
        len(sample), alpha
    )
    return ci_lower, ci_upper


def jackknife_ci(sample: np.ndarray, alpha: float = _ALPHA) -> tuple[float, float]:
    n = len(sample)
    jackknife_means = []

    for i in range(n):
        jackknife_sample = np.delete(sample, i)
        jackknife_means.append(np.mean(jackknife_sample))

    jackknife_mean = np.mean(jackknife_means)
    sample_mean = np.mean(sample)

    jackknife_se = np.sqrt(
        ((n - 1) / n) * np.sum((jackknife_means - jackknife_mean) ** 2)
    )

    t_alpha = stats.t.ppf(1 - (1 - alpha) / 2, df=n - 1)

    margin_of_error = t_alpha * jackknife_se
    ci_lower = sample_mean - margin_of_error
    ci_upper = sample_mean + margin_of_error

    return ci_lower, ci_upper


def bootstrap_ci(
    sample: np.ndarray, alpha: float = _ALPHA, n_bootstrap: int = 1000
) -> tuple[float, float]:
    n = len(sample)
    bootstrap_means = []

    for _ in range(n_bootstrap):
        bootstrap_sample = np.random.choice(sample, size=n, replace=True)
        bootstrap_means.append(np.mean(bootstrap_sample))

    lower_percentile = (1 - alpha) / 2 * 100
    upper_percentile = (1 - (1 - alpha) / 2) * 100

    ci_lower = np.percentile(bootstrap_means, lower_percentile)
    ci_upper = np.percentile(bootstrap_means, upper_percentile)

    return float(ci_lower), float(ci_upper)


_TEST_SIZE: int = 1000


def process_ci(ci, test_size: int = _TEST_SIZE):
    uniform_count = 0
    normal_count = 0
    exponential_count = 0
    for _ in range(test_size):
        ci_lower, ci_upper = ci(generate_uniform_numpy())
        if ci_lower < 0 and ci_upper > 0:
            uniform_count += 1

        ci_lower, ci_upper = ci(generate_normal_numpy())
        if ci_lower < 0 and ci_upper > 0:
            normal_count += 1

        ci_lower, ci_upper = ci(generate_exponential_numpy())
        if ci_lower < 0 and ci_upper > 0:
            exponential_count += 1

    print(
        f"{ci.__name__}:\n\tuniform: {uniform_count / test_size}\n\tnormal: {normal_count / test_size}\n\texponential: {exponential_count / test_size}"
    )


def process_generator(generator, test_size: int = _TEST_SIZE, alpha: float = _ALPHA):
    as_ci_count = 0
    st_ci_count = 0
    hh_ci_count = 0
    jk_ci_count = 0
    bs_ci_count = 0
    for _ in range(test_size):
        values = generator()
        ci_lower, ci_upper = asymptotic_ci(values, alpha)
        if ci_lower < 0 and ci_upper > 0:
            as_ci_count += 1
        ci_lower, ci_upper = student_ci(values, alpha)
        if ci_lower < 0 and ci_upper > 0:
            st_ci_count += 1
        ci_lower, ci_upper = horwitz_horwitz_ci(values, alpha)
        if ci_lower < 0 and ci_upper > 0:
            hh_ci_count += 1
        ci_lower, ci_upper = jackknife_ci(values, alpha)
        if ci_lower < 0 and ci_upper > 0:
            jk_ci_count += 1
        ci_lower, ci_upper = bootstrap_ci(values, alpha)
        if ci_lower < 0 and ci_upper > 0:
            bs_ci_count += 1
    return np.array(
        [
            as_ci_count / test_size,
            st_ci_count / test_size,
            hh_ci_count / test_size,
            jk_ci_count / test_size,
            bs_ci_count / test_size,
        ]
    )


def build_plot_for_prob(
    generator,
    test_sizes: list[int] = [20, 50, 100, 250, 500, 1000],
    alpha: float = _ALPHA,
):
    complex_data = [
        process_generator(generator, test_size, alpha) for test_size in test_sizes
    ]
    x = [point[0] for point in complex_data]
    y = [point[1] for point in complex_data]
    z = [point[2] for point in complex_data]
    w = [point[3] for point in complex_data]
    t = [point[4] for point in complex_data]
    plt.figure(figsize=(12, 8))

    plt.plot(test_sizes, x, "o-", label="Asymptotic", linewidth=2, markersize=6)
    plt.plot(test_sizes, y, "o-", label="Student", linewidth=2, markersize=6)
    plt.plot(test_sizes, z, "o-", label="Horwitz", linewidth=2, markersize=6)
    plt.plot(test_sizes, w, "o-", label="JackKnife", linewidth=2, markersize=6)
    plt.plot(test_sizes, t, "o-", label="Bootstrap", linewidth=2, markersize=6)

    plt.legend()
    plt.title("True probability " + generator.__name__ + f" with alpha = {alpha}")
    plt.grid(True, alpha=0.3)
    plt.show()


def process_interval(generator, test_size: int = _TEST_SIZE, alpha: float = _ALPHA):
    as_ci_count = 0
    st_ci_count = 0
    hh_ci_count = 0
    jk_ci_count = 0
    bs_ci_count = 0
    for _ in range(test_size):
        values = generator()
        ci_lower, ci_upper = asymptotic_ci(values, alpha)
        as_ci_count += ci_upper - ci_lower
        ci_lower, ci_upper = student_ci(values, alpha)
        st_ci_count += ci_upper - ci_lower
        ci_lower, ci_upper = horwitz_horwitz_ci(values, alpha)
        hh_ci_count += ci_upper - ci_lower
        ci_lower, ci_upper = jackknife_ci(values, alpha)
        jk_ci_count += ci_upper - ci_lower
        ci_lower, ci_upper = bootstrap_ci(values, alpha)
        bs_ci_count += ci_upper - ci_lower

    return np.array(
        [
            as_ci_count / test_size,
            st_ci_count / test_size,
            hh_ci_count / test_size,
            jk_ci_count / test_size,
            bs_ci_count / test_size,
        ]
    )


def build_plot_for_range(
    generator,
    test_sizes: list[int] = [20, 50, 100, 250, 500, 1000],
    alpha: float = _ALPHA,
):
    complex_data = [
        process_interval(generator, test_size, alpha) for test_size in test_sizes
    ]
    x = [point[0] for point in complex_data]
    y = [point[1] for point in complex_data]
    z = [point[2] for point in complex_data]
    w = [point[3] for point in complex_data]
    t = [point[4] for point in complex_data]

    plt.figure(figsize=(12, 8))

    plt.plot(test_sizes, x, "o-", label="Asymptotic", linewidth=2, markersize=6)
    plt.plot(test_sizes, y, "o-", label="Student", linewidth=2, markersize=6)
    plt.plot(test_sizes, z, "o-", label="Horwitz", linewidth=2, markersize=6)
    plt.plot(test_sizes, w, "o-", label="JackKnife", linewidth=2, markersize=6)
    plt.plot(test_sizes, t, "o-", label="Bootstrap", linewidth=2, markersize=6)

    plt.legend()
    plt.title("Interval range " + generator.__name__ + f" with alpha = {alpha}")
    plt.grid(True, alpha=0.3)
    plt.show()


if __name__ == "__main__":
    uniform_values = generate_uniform_numpy()
    print(asymptotic_ci(uniform_values))
    print(student_ci(uniform_values))
    print(horwitz_horwitz_ci(uniform_values))

    normal_values = generate_normal_numpy()

    exponential_values = generate_exponential_numpy()
    process_ci(asymptotic_ci)
    process_ci(student_ci)
    process_ci(horwitz_horwitz_ci)

    build_plot_for_prob(generate_uniform_numpy)
    build_plot_for_prob(generate_normal_numpy)
    build_plot_for_prob(generate_exponential_numpy)

    build_plot_for_range(generate_uniform_numpy)
    build_plot_for_range(generate_normal_numpy)
    build_plot_for_range(generate_exponential_numpy)

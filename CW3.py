import matplotlib.pyplot as plt
import CW2

_DELTA: float = 0.000001


def get_expected_value(nums: list[complex]) -> complex:
    return sum(nums) / len(nums)


def test_func(nums: list[complex]) -> complex:
    expected_value: complex = get_expected_value(nums)
    return (
        complex((1 / (len(nums) - 1)) * sum([(x - expected_value) ** 2 for x in nums]))
    ) ** 0.5


def get_dif(nums: list[complex], index: int, delta: float, func) -> float:
    assert index in range(0, len(nums))

    p1: float = func(nums).real
    old_value: complex = nums[index]
    nums[index] += delta
    p2 = func(nums).real
    nums[index] = old_value
    return (p1 - p2).real / delta


def test_base_func(nums: list[complex]) -> complex:
    return sum(nums)


def get_dif_complex(
    nums: list[float | complex], index: int, delta: float, func
) -> float:
    assert index in range(0, len(nums))
    old_value: complex = nums[index]
    nums[index] = complex(nums[index]) + 1j * delta
    result: float = -func(nums).imag / delta
    nums[index] = old_value
    return result


_DEFAULT_NUMS_SIZE: int = 10
_DELTA_LIST_SIZE: int = 50
_NUMS_LOG_SIZE: int = 3

if __name__ == "__main__":
    nums: list[complex] = CW2.generate_distribution(_DEFAULT_NUMS_SIZE)  # type: ignore
    print(nums)
    for index in range(_DEFAULT_NUMS_SIZE):
        print(
            f"num = {nums[index]}, linear_dif = {get_dif(nums, index, _DELTA, test_func)}, complex_dif = {get_dif_complex(nums, index, _DELTA, test_func)}"
        )
    print("=" * 80)

    fig, ax = plt.subplots(layout="constrained")
    delta_list: list[int] = list(10**log for log in range(-_DELTA_LIST_SIZE, 1))
    complex_dif: list[float] = list()
    base_dif: list[float] = list()

    for delta in delta_list:
        complex_dif.append(get_dif_complex(nums, 0, delta, test_func))
        base_dif.append(get_dif(nums, 0, delta, test_func))

    ax.plot(delta_list, base_dif, label="base")
    ax.plot(delta_list, complex_dif, label="complex")
    plt.xscale("log")

    plt.legend(loc="best", fontsize="medium", frameon=True, ncol=1)
    ax.set_title("Complex vs Base")

    # fig, ax = plt.subplots(layout="constrained")
    # nums_size: list[int] = [10**x for x in range(1, _NUMS_LOG_SIZE + 1)]
    # for size in nums_size:
    #     nums: list[float | complex] = CW2.generate_distribution(size)  # type: ignore
    #     _delta_list: list[float] = list()
    #     complex_dif: list[float] = list()

    #     for step in range(1, 11):
    #         parameter_delta = 0.01 * step
    #         _delta_list.append(parameter_delta)
    #         complex_dif.append(
    #             sum(
    #                 get_dif(nums, index, _DELTA, CW2.get_variance) * parameter_delta
    #                 for index in range(len(nums))
    #             )
    #         )

    #     ax.plot(_delta_list, complex_dif, label=f"size = {size}")
    # plt.legend(loc="best", fontsize="medium", frameon=True, ncol=1)
    # ax.set_title("Variance")

    plt.show()

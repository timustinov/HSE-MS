import random
import matplotlib.pyplot as plt
from CW3 import get_dif_complex, get_expected_value, get_dif  # noqa: F401


class Variable:
    def __init__(self, value, children=(), op=""):
        self.value = value
        self.children = children
        self.op = op
        self.grad = 0.0

    def __add__(self, other):
        other = other if isinstance(other, Variable) else Variable(other)
        return Variable(self.value + other.value, children=(self, other), op="add")

    def __mul__(self, other):
        other = other if isinstance(other, Variable) else Variable(other)
        return Variable(self.value * other.value, children=(self, other), op="mul")

    def __repr__(self):
        return f"Variable(value={self.value}, grad={self.grad})"

    def backward(self, grad=1.0):
        self.grad += grad
        if self.op == "add":
            self.children[0].backward(grad * 1.0)
            self.children[1].backward(grad * 1.0)

        elif self.op == "mul":
            a, b = self.children[0], self.children[1]
            a.backward(grad * b.value)
            b.backward(grad * a.value)


def test_func(nums: list[complex]) -> complex:
    expected_value: complex = get_expected_value(nums)
    return complex(sum([(x - expected_value) ** 2 / (1 - len(nums)) for x in nums]))


def get_pair(size: int, delta: float, index: int) -> tuple[float, float]:
    nums = [Variable(random.random()) for _ in range(size)]
    expected_value: float = (
        -1 * get_expected_value([complex(x.value) for x in nums]).real
    )

    square_sum_part = (nums[0] + expected_value) * (nums[0] + expected_value)
    for i in range(1, len(nums)):
        square_sum_part += (
            (nums[i] + expected_value)
            * (nums[i] + expected_value)
            * Variable(1 / (size - 1))
        )

    # sum_part.backward()
    square_sum_part.backward()
    for i in range(len(nums)):
        print(
            f"AD result = {nums[i].grad}; base dif = {get_dif([var.value for var in nums], i, delta, test_func)}"
        )
    return nums[index].grad, get_dif(
        [var.value for var in nums], index, delta, test_func
    )


def build_plot(size: int):
    """
    Не справился с управлением. В такой имплементации достаточно сложно контролировать консистентность выборки,
    но можно заметить по логу, что такая реализация точнее при маленьких дельта.
    """
    delta_list = [10 ** (x) for x in range(-size, 0)]
    AD_res: list[float] = list()
    def_res: list[float] = list()
    for delta in delta_list:
        pair = get_pair(_SIZE, delta, 0)
        AD_res.append(pair[0])
        def_res.append(pair[0])

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(delta_list, AD_res, label="AD")
    ax.plot(delta_list, def_res, label="default")
    plt.xscale("log")

    plt.legend(loc="best", fontsize="medium", frameon=True, ncol=1)
    ax.set_title("Complex vs Base")


_SIZE: int = 10

if __name__ == "__main__":
    build_plot(50)
    plt.show()

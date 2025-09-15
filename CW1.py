import random
import math
import numpy
import scipy


def distr1() -> float:
    return random.random()


def reverse_cum_distr(val: float, x_0: float, omega: float) -> float:
    return x_0 + omega * math.tan(math.pi * (val - 0.5))


def distr2(x_0: float, omega: float) -> float:
    val = random.random()
    return reverse_cum_distr(val, x_0, omega)


def mgf(val: float, sigma: float, delta: float) -> float:
    return numpy.exp((-0.5) * (sigma**2 * val**2 - delta * abs(val)))


def image_func(x: float, val: float, sigma: float, delta: float) -> float:
    result = numpy.exp(-1j * val * x) * mgf(val, sigma, delta)
    return result.real


def prob(x: float, sigma: float, delta: float) -> float:
    _INTERVAL: float = 10000
    return scipy.integrate.quad(
        lambda val: image_func(x, val, sigma, delta), -_INTERVAL, _INTERVAL
    )


_ITERATION: int = 1000000

# class generator_3(rv_continuous):
#     "distribution 3"

#     def _pdf(self, x):  # type: ignore
#         return prob(x, 0, 1)

if __name__ == "__main__":
    nums = list()
    nums1 = list()
    for _ in range(_ITERATION):
        nums.append(distr2(0, 0.5))
    print(sum(nums) / _ITERATION)
    print(prob(0, 0, 1))
    # gen = generator_3(name="idk")
    # for _ in range(100):
    # print(gen.rvs())

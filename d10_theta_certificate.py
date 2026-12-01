"""Exact finite rectangle bounds for the degree-five D10 Hecke theta kernel."""

from fractions import Fraction
from functools import lru_cache
from math import ceil, floor, isqrt


cutoff = 10_000
scale = 2**32
ratio = Fraction(65, 64)
maximum_A = Fraction(43, 2)
first, stop = -576, 256


@lru_cache(None)
def power(index):
    return ratio**index


def lower_log_index(value):
    """Return j for which ratio**j <= value < ratio**(j+1)."""
    low, high = -1, 1
    while power(low) > value:
        low *= 2
    while power(high) <= value:
        high *= 2
    while high - low > 1:
        middle = (high + low) // 2
        if power(middle) <= value:
            low = middle
        else:
            high = middle
    return low


def exp_taylor(degree, value):
    total = Fraction(1)
    for k in range(degree, 0, -1):
        total = 1 - value * total / k
    return total


@lru_cache(None)
def scaled_exp(index):
    """Enclose scale * exp(-ratio**index) by integers."""
    t = power(index)
    if t >= 32:
        return 0, 1
    if t <= Fraction(1, scale):
        return scale - 1, scale
    v = floor(scale * t)
    lower = exp_taylor(201, Fraction(v + 1, scale))
    upper = exp_taylor(200, Fraction(v, scale))
    return max(0, floor(scale * lower)), min(scale, ceil(scale * upper))


def convolution(sequence):
    result = [0] * (2 * len(sequence) - 1)
    for i, a in enumerate(sequence):
        for j, b in enumerate(sequence):
            result[i + j] += a * b
    return result


def ideal_counts():
    principal_norms = {
        (x*x + 47*y*y) // 4
        for x in range(2 * isqrt(cutoff) + 1)
        for y in range(2 * isqrt(cutoff // 47) + 2)
        if (x - y) % 2 == 0
    }
    counts = [0] * (cutoff + 1)
    counts[1] = 1
    primes = bytearray([1]) * (cutoff + 1)
    for prime in range(2, cutoff + 1):
        if not primes[prime]:
            continue
        primes[prime*prime:cutoff+1:prime] = bytes(len(primes[prime*prime:cutoff+1:prime]))
        if prime == 2:
            continue
        if prime == 47:
            degrees = (1, 1, 1)
        elif pow(-47, (prime - 1) // 2, prime) == prime - 1:
            degrees = (1, 2, 2)
        elif prime in principal_norms:
            degrees = (1,) * 5
        else:
            degrees = (5,)
        for degree in degrees:
            norm = prime**degree
            for n in range(norm, cutoff + 1, norm):
                counts[n] += counts[n // norm]
    return counts


def outer_sum(conv, log_index, upper):
    result = 0
    for index, count in enumerate(conv):
        k = index + 2 * first
        result += count * scaled_exp(log_index - 2*(k + 2*upper))[upper]
    return result


lower = convolution([scaled_exp(i + 1)[0] for i in range(first, stop)])
upper = convolution([scaled_exp(i)[1] for i in range(first, stop)])
counts = ideal_counts()
j_one = lower_log_index(1 / maximum_A**2)
lower_sum = outer_sum(lower, j_one + 1, False)
weights = {}
for n in range(2, cutoff + 1):
    if counts[n]:
        j = lower_log_index(Fraction(n*n) / maximum_A**2)
        weights[j] = weights.get(j, 0) + counts[n]
upper_sum = sum(count * outer_sum(upper, j, True) for j, count in weights.items())

print("total ideal counts", sum(counts), "nonempty bins", len(weights))
print("upper numerator", upper_sum)
print("lower numerator", lower_sum)
assert 2 * Fraction(upper_sum, scale**3 * 64**2) < Fraction(5281, 1000)
assert 2 * Fraction(lower_sum, scale**3 * 65**2) > Fraction(5452, 1000)

# pi < 22/7 and e > sum(1/k! for k=0,...,4) = 65/24.
zeta_two_bound = Fraction(242, 147)
e_lower = Fraction(65, 24)
tail = 2 * (3 / e_lower)**3 * 120**2 * maximum_A**6 * zeta_two_bound**5 / cutoff**4
assert tail < Fraction(5, 1000)
assert power(stop) > 52
edge = power(2 * first) / 2 + Fraction(53, 2**52)
rectangle_complement = 4 * maximum_A**2 / e_lower * zeta_two_bound**5 * edge
assert rectangle_complement < Fraction(1, 1000)

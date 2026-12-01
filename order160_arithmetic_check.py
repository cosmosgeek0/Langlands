"""Exact sextic-resolvent and elementary arithmetic checks; standard library only.

This verifies the displayed resolvent directly from its invariant, without
numerical root approximations or a stored table of Galois resolvents.
"""
from functools import lru_cache
from itertools import combinations, permutations

ZERO = (0, 0, 0, 0, 0)
ONE = {ZERO: 1}


def add(a, b, scale=1):
    out = dict(a)
    for monomial, coefficient in b.items():
        value = out.get(monomial, 0) + scale * coefficient
        if value:
            out[monomial] = value
        else:
            out.pop(monomial, None)
    return out


def mul(a, b):
    out = {}
    for u, c in a.items():
        for v, d in b.items():
            uv = tuple(x + y for x, y in zip(u, v))
            out[uv] = out.get(uv, 0) + c * d
    return {u: c for u, c in out.items() if c}


elementary = [ONE]
for degree in range(1, 6):
    elementary.append({tuple(int(i in subset) for i in range(5)): 1
                       for subset in combinations(range(5), degree)})


@lru_cache(None)
def elementary_product(powers):
    if not any(powers):
        return ONE
    i = next(i for i, value in enumerate(powers) if value)
    smaller = list(powers)
    smaller[i] -= 1
    return mul(elementary_product(tuple(smaller)), elementary[i + 1])


def elementary_value(poly):
    """Evaluate a symmetric polynomial at e=(-1,1,1,-2,1)."""
    values = (-1, 1, 1, -2, 1)
    remainder = dict(poly)
    answer = 0
    while remainder:
        lead = max(remainder)
        assert all(lead[i] >= lead[i + 1] for i in range(4)), lead
        coefficient = remainder[lead]
        powers = tuple(lead[i] - (lead[i + 1] if i < 4 else 0)
                       for i in range(5))
        ev = 1
        for value, exponent in zip(values, powers):
            ev *= value ** exponent
        answer += coefficient * ev
        remainder = add(remainder, elementary_product(powers), -coefficient)
    return answer


def invariant(permutation):
    out = {}
    for i in range(5):
        for step in (1, 2):
            exponent = [0] * 5
            exponent[permutation[i]] += 2
            exponent[permutation[(i - step) % 5]] += 1
            exponent[permutation[(i + step) % 5]] += 1
            key = tuple(exponent)
            out[key] = out.get(key, 0) + 1
    return tuple(sorted(out.items()))


orbit = sorted({invariant(p) for p in permutations(range(5))})
assert len(orbit) == 6
# Descending t coefficients of the product of (t-F) over the orbit.
coefficients = [ONE]
for entries in orbit:
    f = dict(entries)
    new = [{} for _ in range(len(coefficients) + 1)]
    for i, coefficient in enumerate(coefficients):
        new[i] = add(new[i], coefficient)
        new[i + 1] = add(new[i + 1], mul(coefficient, f), -1)
    coefficients = new
result = [elementary_value(coefficient) for coefficient in coefficients]
assert result == [1, -14, 71, -117, -138, -1802, 10835]
# Synthetic division by t-5, including the remainder.
quotient = [result[0]]
for coefficient in result[1:]:
    quotient.append(coefficient + 5 * quotient[-1])
assert quotient == [1, -9, 26, 13, -73, -2167, 0]
assert sum(quotient[i] * 5 ** (5 - i) for i in range(6)) == -1457
print("invariant orbit size:", len(orbit))
print("resolvent coefficients:", result)
print("quotient and remainder:", quotient)


def poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


polys = [(-1, -2, -1, 1, 1, 1),
         (-1, 3, -3, 2, -1, 1),
         (-1, -2, -2, -1, 0, 1)]

# The ten pair-products of the five roots separate into the displayed quintics.
pair_coefficients = [ONE]
for i, j in combinations(range(5), 2):
    exponent = tuple(int(k in (i, j)) for k in range(5))
    monomial = {exponent: 1}
    new = [{} for _ in range(len(pair_coefficients) + 1)]
    for k, coefficient in enumerate(pair_coefficients):
        new[k] = add(new[k], coefficient)
        new[k + 1] = add(new[k + 1], mul(coefficient, monomial), -1)
    pair_coefficients = new
pair_result = [elementary_value(c) for c in pair_coefficients]
assert pair_result == list(reversed(poly_mul(polys[1], polys[2])))
print("pair-product polynomial coefficients:", pair_result)


def determinant(matrix):
    """Fraction-free Bareiss elimination with exact divisions."""
    a = [list(row) for row in matrix]
    n = len(a)
    sign, previous = 1, 1
    for k in range(n - 1):
        if not a[k][k]:
            pivot = next((i for i in range(k + 1, n) if a[i][k]), None)
            if pivot is None:
                return 0
            a[k], a[pivot] = a[pivot], a[k]
            sign *= -1
        current = a[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                value = a[i][j] * current - a[i][k] * a[k][j]
                assert value % previous == 0
                a[i][j] = value // previous
            a[i][k] = 0
        previous = current
    return sign * a[-1][-1]


def discriminant(f):
    degree = len(f) - 1
    fd = list(reversed(f))
    derivative = [degree * fd[0]] + [(degree - i) * fd[i]
                                     for i in range(1, degree)]
    size = 2 * degree - 1
    matrix = [[0] * k + fd + [0] * (size - k - len(fd))
              for k in range(degree - 1)]
    matrix += [[0] * k + derivative + [0] * (size - k - len(derivative))
               for k in range(degree)]
    return (-1) ** (degree * (degree - 1) // 2) * determinant(matrix)


def remainder(a, f, modulus):
    out = [x % modulus for x in a]
    while len(out) >= len(f):
        lead = out[-1]
        shift = len(out) - len(f)
        for i, coefficient in enumerate(f):
            out[shift + i] = (out[shift + i] - lead * coefficient) % modulus
        while out and out[-1] == 0:
            out.pop()
    return out


def mod_power(exponent, f, modulus):
    out, base = [1], [0, 1]
    while exponent:
        if exponent & 1:
            out = remainder(poly_mul(out, base), f, modulus)
        base = remainder(poly_mul(base, base), f, modulus)
        exponent //= 2
    return out


for f in polys:
    assert discriminant(f) == 2209
print("quintic discriminants:", [discriminant(f) for f in polys])

for j, exponent in ((1, 3), (2, 5)):
    composed = [0] * (exponent * 5 + 1)
    for i, coefficient in enumerate(polys[j]):
        composed[exponent * i] = coefficient
    assert remainder(composed, polys[0], 2) == []
print("mod-2 adjacent and diagonal substitutions: passed")

mod4_expected = ([0, 0, 2, 0, 2], [0, 2, 2], [2, 0, 2, 0, 2])
for f, expected in zip(polys, mod4_expected):
    r = mod_power(32, f, 4)
    r += [0] * max(0, 2 - len(r))
    r[1] = (r[1] - 1) % 4
    while r and r[-1] == 0:
        r.pop()
    assert r == expected
print("mod-4 x^32-x remainders:", mod4_expected)

factor_data = [(2, 41, 28), (32, 35, 20), (36, 20, 9)]
for f, (a, b, c) in zip(polys, factor_data):
    product = poly_mul(poly_mul((-a, 1), poly_mul((-b, 1), (-b, 1))),
                       poly_mul((-c, 1), (-c, 1)))
    assert all((x - y) % 47 == 0 for x, y in zip(f, product))
    print("47 residue roots and quadratic signs:", (a, b, c),
          tuple(1 if pow(x, 23, 47) == 1 else -1 for x in (a, b, c)))

print("all exact checks passed")

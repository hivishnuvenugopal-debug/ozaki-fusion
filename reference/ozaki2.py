"""Exact reference for DGEMM emulation with Ozaki scheme II.

This module defines what the GPU code must compute. It is written for clarity
and exactness, not speed: every step uses Python integers of unlimited size, so
no step can round or overflow unnoticed. Floating point appears only in the
inputs and in the single final rounding.

Method (Ozaki, Uchino, Imamura, arXiv 2504.08009), for C = A * B with
A of size m x k and B of size k x n:

  1. scale     A' = trunc(2^s_i * A),  B' = trunc(B * 2^t_j)
               One power of two per row of A and per column of B.
  2. reduce    A'_q = A' mod m_q,  B'_q = B' mod m_q      (fits INT8)
  3. multiply  P_q = A'_q * B'_q                          (fits INT32, exact)
  4. reduce    R_q = P_q mod m_q                          (fits UINT8)
  5. CRT       X = the integer with X = R_q (mod m_q) for all q
  6. unscale   C = X * 2^-(s_i + t_j), rounded once to FP64

Only two steps lose information: the truncation in step 1 and the rounding in
step 6. Steps 2 to 5 are exact, so the GPU must match them bit for bit.

Conventions shared with the GPU code:
  * INT8 residues are balanced: in [-(m-1)/2, (m-1)/2] for odd m, and in
    [-128, 127] for m = 256.
  * UINT8 residues are in [0, m).
  * trunc rounds toward zero.

  * A' and B' can exceed 2^63 with 17 or more moduli, so INT64 cannot hold
    them. FP64 can, exactly: scaling by a power of two and truncating never
    adds significant bits. GPU code should keep them in FP64. Limiting the
    entries to INT64 instead would waste the extra moduli and cost accuracy
    when the exponents in a row are widely spread.

Integer matrices are NumPy arrays with dtype=object holding Python integers.
"""

from fractions import Fraction
from math import prod

import numpy as np

# Pairwise coprime moduli: from 256 downwards, every number that shares no factor with
# the ones before it. They need not be prime: 256 = 2^8, 255 = 3*5*17,
# 253 = 11*23, 247 = 13*19 and 217 = 7*31 share no factor with each other or
# with the primes in the list. 256 is the largest modulus whose balanced
# residues fit INT8.
MODULI = (256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
          223, 217, 211, 199, 197, 193, 191, 181, 179, 173)

# A product of two INT8 values is at most 128^2 = 2^14, and the sum of k of them
# must stay at or below 2^31 - 1.
MAX_K = (2**31 - 1) // 2**14


def select_moduli(count):
    """Return the first `count` moduli."""
    if not 2 <= count <= len(MODULI):
        raise ValueError(f"number of moduli must be 2 to {len(MODULI)}")
    return MODULI[:count]


# ---- Exact conversion of floating-point input ---------------------------------

def _row_as_integers(row):
    """Write a row of doubles exactly as integers p_l times one power 2^e.

    Every finite double is an integer divided by a power of two. Using the
    largest denominator in the row makes all p_l integers.
    """
    ratios = [float(x).as_integer_ratio() for x in row]
    e = -max(den.bit_length() - 1 for _, den in ratios)
    return [num << (-e - (den.bit_length() - 1)) for num, den in ratios], e


def _check_input(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"incompatible shapes {a.shape} and {b.shape}")
    if min(*a.shape, *b.shape) < 1:
        raise ValueError("empty matrices are not supported")
    if a.shape[1] > MAX_K:
        raise ValueError(f"k = {a.shape[1]} could overflow INT32 (max {MAX_K})")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        # The library sends these inputs to native DGEMM instead.
        raise ValueError("NaN and Inf are outside the scope of the scheme")
    return a, b


# ---- Step 1: scaling -----------------------------------------------------------

def product_limit(moduli):
    """Largest |X| that the CRT can recover: H = floor((M - 1) / 2).

    X is known only modulo M = prod(moduli), so distinct results must lie in an
    interval shorter than M. [-H, H] is the symmetric choice.
    """
    return (prod(moduli) - 1) // 2


def _row_shift(row, limit):
    """Largest shift s that is safe for one row (or one column of B).

    By the Cauchy-Schwarz inequality,
        |sum_l a'_il * b'_lj| <= ||a'_i||_2 * ||b'_j||_2,
    so it is enough that every scaled row and column has squared norm <= H.
    Truncation only makes entries smaller, so the bound can be checked on the
    values before truncation.
    """
    p, e = _row_as_integers(row)
    norm2 = sum(x * x for x in p)
    if norm2 == 0:
        return 0  # zero row: any shift works, so use a fixed one

    # Find the largest u with 4^u * norm2 <= limit. The bit lengths give a
    # starting value that is never too small.
    def fits(u):
        if u >= 0:
            return (norm2 << (2 * u)) <= limit
        return norm2 <= (limit << (-2 * u))

    u = (limit.bit_length() - norm2.bit_length()) // 2 + 1
    while not fits(u):
        u -= 1
    return u - e  # entries are p * 2^e, so p * 2^u = entry * 2^(u - e)


def compute_shifts(a, b, moduli):
    """Return (s, t): shift per row of A and per column of B.

    A GPU version computes the norms in floating point and has to round them
    up, so near a boundary its shift may be one smaller than this exact value.
    That is valid. Pass the GPU's shifts to `ozaki2_gemm` to compare all later
    steps bit for bit.
    """
    a, b = _check_input(a, b)
    limit = product_limit(moduli)
    return ([_row_shift(row, limit) for row in a],
            [_row_shift(col, limit) for col in b.T])


def _scale_row(row, shift):
    """trunc(entry * 2^shift) as exact integers."""
    p, e = _row_as_integers(row)
    u = shift + e
    if u >= 0:
        return [x << u for x in p]
    # Python's >> rounds toward minus infinity, so shift the magnitude and
    # restore the sign to round toward zero.
    return [(abs(x) >> -u) * (1 if x >= 0 else -1) for x in p]


def _object_matrix(rows):
    """Build a 2-D array of Python integers without conversion to INT64."""
    out = np.empty((len(rows), len(rows[0])), dtype=object)
    for i, row in enumerate(rows):
        out[i, :] = row
    return out


def scale(a, b, s, t):
    """Step 1: return the integer matrices A' and B'."""
    return (_object_matrix([_scale_row(r, si) for r, si in zip(a, s)]),
            _object_matrix([_scale_row(c, tj) for c, tj in zip(b.T, t)]).T)


def check_scaled(a_int, b_int, moduli):
    """Raise if a product of the scaled matrices could leave the CRT range."""
    limit = product_limit(moduli)
    for name, rows in (("row of A", a_int), ("column of B", b_int.T)):
        for i, row in enumerate(rows):
            if sum(x * x for x in row) > limit:
                raise ValueError(f"{name} {i}: product could exceed the CRT range")


# ---- Steps 2 to 4: work modulo each m -------------------------------------------

def balanced_residue(x, m):
    """Step 2: x mod m as INT8, using the representative closest to zero."""
    half = m // 2
    # For m = 256 the class of 128 becomes -128, because +128 is not an INT8.
    return ((x + half) % m - half).astype(np.int8)


def residue_gemm(a_res, b_res):
    """Step 3: INT8 matrix product with exact INT32 sums."""
    # Computed in INT64, then checked, so that an overflow cannot go unnoticed.
    c = a_res.astype(np.int64) @ b_res.astype(np.int64)
    if np.abs(c).max() > 2**31 - 1:
        raise OverflowError("INT32 accumulator overflow")
    return c.astype(np.int32)


def nonnegative_residue(c, m):
    """Step 4: INT32 product reduced to UINT8 in [0, m)."""
    # NumPy's % returns a result with the sign of m, so it is never negative.
    return (c % m).astype(np.uint8)


# ---- Step 5: Chinese Remainder Theorem ------------------------------------------

def crt_weights(moduli):
    """Return (M, w) with w_q = 1 (mod m_q) and w_q = 0 (mod all other moduli).

    w_q = (M / m_q) * inverse(M / m_q mod m_q). Then sum_q r_q * w_q has the
    required residue r_q for every modulus.
    """
    big_m = prod(moduli)
    weights = []
    for m in moduli:
        cofactor = big_m // m
        weights.append(cofactor * pow(cofactor, -1, m))
    return big_m, weights


def crt_reconstruct(residues, moduli):
    """Step 5: return the integer X with the given residues and |X| <= M/2."""
    big_m, weights = crt_weights(moduli)
    x = sum(r.astype(object) * w for r, w in zip(residues, weights)) % big_m
    # x is in [0, M). Values in the upper half stand for negative numbers.
    return np.where(x > product_limit(moduli), x - big_m, x)


# ---- Step 6: back to floating point ---------------------------------------------

def round_to_double(value):
    """Round an exact rational once, to nearest even, including subnormals."""
    try:
        return float(value)  # Fraction to float is correctly rounded
    except OverflowError:
        return float("inf") if value > 0 else float("-inf")


def _times_power_of_two(x, e):
    return Fraction(x << e) if e >= 0 else Fraction(x, 1 << -e)


def unscale_exact(x, s, t):
    """X_ij * 2^-(s_i + t_j) as exact fractions."""
    out = np.empty(x.shape, dtype=object)
    for i, j in np.ndindex(x.shape):
        out[i, j] = _times_power_of_two(x[i, j], -(s[i] + t[j]))
    return out


# ---- Complete scheme --------------------------------------------------------------

def ozaki2_gemm(a, b, num_moduli=16, alpha=1.0, beta=0.0, c=None, shifts=None):
    """Compute alpha * A * B + beta * C and keep every intermediate result.

    Returns a dict:
      moduli, s, t   parameters
      a_int, b_int   step 1, Python integers
      a_res, b_res   step 2, INT8,  one matrix per modulus
      p32            step 3, INT32, one matrix per modulus
      r8             step 4, UINT8, one matrix per modulus
      x              step 5, Python integers
      c              step 6, FP64

    alpha and beta are applied exactly before the single final rounding. GPU
    code applies them in floating point, so its last bits may differ unless
    alpha = 1 and beta = 0. As in BLAS, C is not read when beta = 0.
    """
    a, b = _check_input(a, b)
    moduli = select_moduli(num_moduli)
    s, t = compute_shifts(a, b, moduli) if shifts is None else shifts
    s, t = [int(v) for v in s], [int(v) for v in t]
    if len(s) != a.shape[0] or len(t) != b.shape[1]:
        raise ValueError("wrong number of shifts")

    a_int, b_int = scale(a, b, s, t)
    check_scaled(a_int, b_int, moduli)

    a_res = [balanced_residue(a_int, m) for m in moduli]
    b_res = [balanced_residue(b_int, m) for m in moduli]
    p32 = [residue_gemm(x, y) for x, y in zip(a_res, b_res)]
    r8 = [nonnegative_residue(p, m) for p, m in zip(p32, moduli)]
    x = crt_reconstruct(r8, moduli)

    exact = unscale_exact(x, s, t) * Fraction(alpha)
    if beta != 0.0:
        c = np.asarray(c, dtype=np.float64)
        if c.shape != exact.shape:
            raise ValueError(f"C has shape {c.shape}, expected {exact.shape}")
        for i, j in np.ndindex(c.shape):
            exact[i, j] += Fraction(beta) * Fraction(c[i, j])
    result = np.array([[round_to_double(v) for v in row] for row in exact])

    return dict(moduli=moduli, s=s, t=t, a_int=a_int, b_int=b_int, a_res=a_res,
                b_res=b_res, p32=p32, r8=r8, x=x, c=result)


# ---- Independent ground truth and error measures -----------------------------------

def scaling_loss(a, b, s, t):
    """How much the truncation can cost: bound of the average error of the worst row or
    column of C, relative to |A| |B|.

    With the scaled entries x of A and y of B, and their cut-off fractions dx and dy,
        |error of c_ij| <= sum_l dx_il |y_lj| + |x_il| dy_lj.
    Adding this up over the columns j of C needs only the sums of |y| and dy over j, and
    not a matrix product. Divided by the same sum of |x| |y|, it bounds the average error
    of row i, in which every column of C counts with its scaled size. Columns likewise.

    An average can hide a single bad entry. It shows what the scheme handles worst: entries
    that are small in their row of A but meet large ones in B.
    """
    a, b = _check_input(a, b)

    def scaled(x, shift):
        # An entry can be so small that scaling it gives 0. It must still count as cut off,
        # so use at least 2^-400. The product of two such numbers is not 0 in FP64, and next
        # to entries of ordinary size they do not matter.
        return np.where(x == 0, 0.0, np.maximum(np.abs(np.ldexp(x, shift)), 2.0**-400))

    x = scaled(a, np.asarray(s)[:, None])
    y = scaled(b, np.asarray(t)[None, :])
    dx, dy = x - np.trunc(x), y - np.trunc(y)

    def worst(x, dx, y, dy):
        size = x @ y.sum(axis=1)
        lost = dx @ y.sum(axis=1) + x @ dy.sum(axis=1)
        return max((p / q for p, q in zip(lost, size) if q > 0), default=0.0)

    return float(max(worst(x, dx, y, dy), worst(y.T, dy.T, x.T, dx.T)))


def exact_product(a, b):
    """The true product A * B as fractions, computed without the scheme."""
    a, b = _check_input(a, b)
    rows = [_row_as_integers(r) for r in a]
    cols = [_row_as_integers(c) for c in b.T]
    p = (_object_matrix([r for r, _ in rows]) @
         _object_matrix([c for c, _ in cols]).T)
    return unscale_exact(p, [-e for _, e in rows], [-e for _, e in cols])


def max_errors(c, a, b):
    """Return the largest error of C against the exact product, two ways.

    relative       max |C - AB| / |AB|. This is the measure used in the papers.
                   It grows without limit where the exact sum cancels.
    componentwise  max |C - AB| / (|A| |B|). Independent of cancellation, so it
                   is the fair way to compare two algorithms.
    Entries with a zero denominator are skipped if exact and give inf if not.
    """
    exact = exact_product(a, b)
    scale_ab = exact_product(np.abs(a), np.abs(b))
    relative = componentwise = 0.0
    for i, j in np.ndindex(exact.shape):
        err = abs(Fraction(float(c[i, j])) - exact[i, j])
        if err == 0:
            continue
        ref, size = abs(exact[i, j]), scale_ab[i, j]
        relative = max(relative, float(err / ref) if ref else float("inf"))
        componentwise = max(componentwise,
                            float(err / size) if size else float("inf"))
    return relative, componentwise


def test_matrix(rows, cols, phi, rng):
    """Random matrix from the papers: (uniform - 0.5) * exp(phi * normal).

    phi controls how widely the exponents are spread, and so how much is lost
    in step 1.
    """
    return ((rng.random((rows, cols)) - 0.5) *
            np.exp(phi * rng.standard_normal((rows, cols))))

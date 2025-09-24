import numpy as np
from numpy.fft import fft, ifft

"""
RLWE helpers (negacyclic x^n + 1) — full, fixed version
- Accurate negacyclic polynomial multiplication via size-2n FFT + wrap (front - back)
- Maclaurin-style map f(s) = sum_{i in I} alpha_i * s^{*i} with fixed (I, alphas)
- Scrambled sample generators (vector and scalar-coefficient variants)
- Minimal demo at bottom

NOTE: For cryptographic-grade accuracy and speed, prefer NTT over float FFT.
This implementation rounds real-FFT results; OK for prototyping / research.
"""

# -----------------------------
# 0) Utilities
# -----------------------------

def mod_q(x, q):
    return np.mod(x, q).astype(np.int64)


# -----------------------------
# 1) Negacyclic convolution (x^n + 1) via 2n-FFT + wrap
#    out = (conv2n[:n] - conv2n[n:2n]) mod q
# -----------------------------

def ring_mul_negacyclic(a, b, q):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = a.shape[0]
    assert b.shape[0] == n, "degree mismatch"

    a2 = np.zeros(2*n, dtype=np.int64); a2[:n] = a
    b2 = np.zeros(2*n, dtype=np.int64); b2[:n] = b

    fa = fft(a2)
    fb = fft(b2)
    conv2n = np.real(ifft(fa * fb))
    conv2n = np.round(conv2n).astype(np.int64) % q

    out = (conv2n[:n] - conv2n[n:2*n]) % q
    return out


def ring_power(s, power, q):
    s = mod_q(s, q)
    if power == 0:
        e0 = np.zeros_like(s); e0[0] = 1; return e0
    out = s.copy()
    for _ in range(power - 1):
        out = ring_mul_negacyclic(out, s, q)
    return out % q


# -----------------------------
# 2) Maclaurin map f(s) = sum alpha_i * s^{*i} (I, alphas are FIXED)
# -----------------------------

def f_of_s_ring(s, I, alphas, q):
    s = mod_q(s, q)
    assert len(I) == len(alphas), "I and alphas must have same length"
    acc = np.zeros_like(s, dtype=np.int64)
    for a, i in zip(alphas, I):
        acc = (acc + int(a) * ring_power(s, i, q)) % q
    return acc


# -----------------------------
# 3) Scrambling helpers (permute + random signs)
# -----------------------------

def _perm_sign(n, rng, p_minus=0.5):
    perm = rng.permutation(n)
    signs = np.where(rng.random(n) < p_minus, -1, 1).astype(np.int64)
    return perm, signs


def _apply_perm_sign(x, perm, signs, q):
    return (x * signs)[perm] % q


# -----------------------------
# 4) RLWE defended samples: full polynomial output per row
#    Given rows A[i] as a_i(x) coeffs, produce B[i] = a_i(x)*f(s) + e_i(x)
# -----------------------------

def gen_defended_samples_scrambled(A, s, chi_sampler, I, alphas, q,
                                   rng=None, p_minus=0.5):
    rng = np.random.RandomState() if rng is None else rng
    A = np.asarray(A, dtype=np.int64) % q
    m, n = A.shape

    s_mac = f_of_s_ring(s, I, alphas, q)

    B = np.zeros((m, n), dtype=np.int64)
    for i in range(m):
        perm_i, sign_i = _perm_sign(n, rng, p_minus=p_minus)

        a_i = A[i]
        a_i_prime = _apply_perm_sign(a_i, perm_i, sign_i, q)
        s_i_prime = _apply_perm_sign(s_mac, perm_i, sign_i, q)

        prod = ring_mul_negacyclic(a_i_prime, s_i_prime, q)
        e_i = chi_sampler(size=n) % q  # polynomial noise per coefficient
        B[i] = (prod + e_i) % q

    return B  # shape (m, n)


# -----------------------------
# 5) RLWE defended samples: scalar per row via a chosen coefficient
#    b[i] = (a_i * f(s))[which_coeff] + e_i (mod q)
# -----------------------------

def gen_defended_samples_scrambled_scalar(A, s, chi_sampler, I, alphas, q,
                                          rng=None, p_minus=0.5, which_coeff=0):
    rng = np.random.RandomState() if rng is None else rng
    A = np.asarray(A, dtype=np.int64) % q
    m, n = A.shape

    s_mac = f_of_s_ring(s, I, alphas, q)

    b = np.zeros(m, dtype=np.int64)
    for i in range(m):
        perm_i, sign_i = _perm_sign(n, rng, p_minus=p_minus)

        a_i = A[i]
        a_i_prime = _apply_perm_sign(a_i, perm_i, sign_i, q)
        s_i_prime = _apply_perm_sign(s_mac, perm_i, sign_i, q)

        prod = ring_mul_negacyclic(a_i_prime, s_i_prime, q)
        e_i = int(chi_sampler(size=1)[0] % q)
        coeff = int(prod[which_coeff])
        b[i] = (coeff + e_i) % q

    return b  # shape (m,)


# -----------------------------
# 6) Simple samplers for testing
# -----------------------------

def chi_gauss_rounded(sigma, seed=None):
    rng = np.random.RandomState(seed)
    def _chi(size):
        return np.round(rng.normal(0.0, sigma, size=size)).astype(np.int64)
    return _chi


def chi_uniform_small(B, seed=None):
    rng = np.random.RandomState(seed)
    def _chi(size):
        return rng.randint(-B, B+1, size=size).astype(np.int64)
    return _chi


# -----------------------------
# 7) Minimal demo
# -----------------------------
if __name__ == "__main__":
    n = 16
    q = 12289  # toy NTT-friendly prime but we use FFT here

    rng = np.random.RandomState(0)
    # secret s: small ternary {−1,0,1}
    s = rng.randint(-1, 2, size=n).astype(np.int64) % q

    # matrix A with m rows of a_i(x)
    m = 8
    A = rng.randint(0, q, size=(m, n), dtype=np.int64)

    # Maclaurin params (fixed)
    I = [0, 1, 3]
    alphas = [1, 3, -1]

    # noise
    chi_poly = chi_uniform_small(2, seed=1)  # small uniform noise per coeff

    # vector (polynomial) outputs per row
    B = gen_defended_samples_scrambled(A, s, chi_poly, I, alphas, q, rng=rng, p_minus=0.5)

    # scalar outputs per row (use constant term)
    b_scalar = gen_defended_samples_scrambled_scalar(A, s, chi_poly, I, alphas, q,
                                                     rng=rng, p_minus=0.5, which_coeff=0)

    print("B shape:", B.shape)
    print("b_scalar shape:", b_scalar.shape)

# Alias for compatibility
ring_mul = ring_mul_negacyclic

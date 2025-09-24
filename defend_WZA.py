# defend_WZA.py (patched)
# Implements the WZA defense scheme with robust RLWE-safe convolution and shape controls.
# - Fixes broadcasting errors by enforcing explicit vector/matrix modes
# - Uses negacyclic folding for x^N + 1 rings
# - Fast exponentiation for polynomial powers
# - Backward-compatible defaults for existing training code (vector mode)

import numpy as np
from scipy.signal import fftconvolve

# -----------------------------
# 0) Utilities
# -----------------------------

def mod_q(x, q):
    return np.mod(x, q).astype(np.int64)


def _as_vec(x):
    """Return x as a contiguous 1D int64 vector of length N."""
    x = np.asarray(x)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    return x.reshape(-1).astype(np.int64)


def negacyclic_wrap_full(full, n, q):
    """Negacyclic wrap for x^n = -1 (RLWE with f(x)=x^n+1).
    full: 1D array of length 2n-1 (or >= n)
    returns: length-n vector (a - b) mod q
    """
    full = _as_vec(full)
    a = full[:n]
    b = full[n:2 * n] if full.shape[0] >= 2 * n else np.zeros(n, dtype=np.int64)
    return (a - b) % q


def circ_wrap_full(full, n, q):
    """Circular wrap for x^n = 1."""
    full = _as_vec(full)
    a = full[:n]
    b = full[n:2 * n] if full.shape[0] >= 2 * n else np.zeros(n, dtype=np.int64)
    return (a + b) % q


# -----------------------------
# 1) Secret sampling (example): sparse binary s
# -----------------------------

def sample_secret_sparse_binary(n, q, h=3, rng=None):
    rng = np.random if rng is None else rng
    s = np.zeros(n, dtype=np.int64)
    ones = rng.choice(n, size=h, replace=False)
    s[ones] = 1
    return s % q


# -----------------------------
# 2) Convolution & polynomial powers over ring (* in the PDF)
#    Implements s^{*i} with ring convolution and reduction
# -----------------------------

USE_FFT = True  # set False to use np.convolve for small N if desired


def negacyclic_cconv(u, v, q):
    """(u * v) mod (x^N+1, q) -> 1D length-N vector.
    Uses FFT-based conv by default; falls back to np.convolve when USE_FFT=False.
    """
    u = _as_vec(u)
    v = _as_vec(v)
    N = u.shape[0]
    if USE_FFT:
        full = np.round(fftconvolve(u, v, mode='full')).astype(np.int64)
    else:
        full = np.convolve(u, v).astype(np.int64)
    out = negacyclic_wrap_full(full, N, q)
    return out


def poly_power_mod(s, power, q, ring="negacyclic"):
    """
    s: length-n vector (poly coeffs mod q)
    power: non-negative integer
    ring: "negacyclic" (x^n+1) or "circular" (x^n-1)
    Returns 1D length-n vector.
    """
    s = _as_vec(s) % q
    n = s.shape[0]
    if power == 0:
        e0 = np.zeros(n, dtype=np.int64); e0[0] = 1
        return e0

    # fast exponentiation
    base = s.copy()
    res = np.zeros(n, dtype=np.int64); res[0] = 1
    p = int(power)
    while p > 0:
        if p & 1:
            if ring == "negacyclic":
                res = negacyclic_cconv(res, base, q)
            else:
                # circular (x^n - 1): fold with + sign
                full = np.round(fftconvolve(res, base, mode='full')).astype(np.int64) if USE_FFT else np.convolve(res, base).astype(np.int64)
                res = circ_wrap_full(full, n, q)
            res %= q
        if ring == "negacyclic":
            base = negacyclic_cconv(base, base, q)
        else:
            full = np.round(fftconvolve(base, base, mode='full')).astype(np.int64) if USE_FFT else np.convolve(base, base).astype(np.int64)
            base = circ_wrap_full(full, n, q)
        base %= q
        p >>= 1
    return res % q


# Optional helpers for explicit 2D representations when needed

def circulant_negacyclic(s):
    """Build C(s) ∈ Z^{N×N} for x^N+1. Row i encodes x^i * s with sign flips."""
    s = _as_vec(s)
    N = s.shape[0]
    C = np.zeros((N, N), dtype=np.int64)
    C[0] = s
    for i in range(1, N):
        # shift right by 1; element that wraps around flips sign
        C[i] = np.roll(C[i - 1], 1)
        C[i, 0] *= -1
    return C


def build_powers_matrix(s, I, q, ring="negacyclic"):
    """F = [s^{*i}] for i ∈ I, shape (N, k)."""
    s = _as_vec(s)
    cols = [poly_power_mod(s, int(i), q, ring=ring) for i in I]
    F = np.stack(cols, axis=1).astype(np.int64)
    return F % q


# -----------------------------
# 3) Maclaurin-based key obfuscation f(s)
#     s' = f(s) = sum_{i in I} alpha_i * (s^{*i})
#     NOTE: (I, alphas) can be fixed system params or randomized per-sample in WZA variants.
# -----------------------------

def f_of_s_fixed(s, I, alphas, q, ring="negacyclic", return_mode="vector"):
    """
    return_mode ∈ {"vector", "powers_matrix", "circulant"}
      - vector (default): f(s) ∈ Z_q^N (length-N)
      - powers_matrix: F ∈ Z_q^{N×k} with columns s^{*i}
      - circulant: C(s) ∈ Z^{N×N}
    Backward-compatible with previous 4-arg call (vector mode).
    """
    if return_mode == "vector":
        assert len(I) == len(alphas), "I and alphas must have the same length"
        s = _as_vec(s) % q
        acc = np.zeros_like(s, dtype=np.int64)
        for a, i in zip(alphas, I):
            spow = poly_power_mod(s, int(i), q, ring=ring)
            acc = (acc + int(a) * spow) % q
        return acc % q
    elif return_mode == "powers_matrix":
        return build_powers_matrix(s, I, q, ring=ring)
    elif return_mode == "circulant":
        return circulant_negacyclic(s)
    else:
        raise ValueError(f"Unknown return_mode={return_mode}")


# -----------------------------
# 4) Key Generation (PDF §3.3.1):
#     Given A, secret s, noise e ~ chi^m
#     b' = A f(s) + e  (Eq. (16)), PK=(A, b'), SK=f(s)
# -----------------------------

def keygen(A, s, I, alphas, q, chi_sampler, ring="negacyclic"):
    """Returns: (PK, SK) where PK = (A, b_prime), SK = f_s"""
    f_s = f_of_s_fixed(s % q, I, alphas, q, ring=ring, return_mode="vector")
    e = chi_sampler(size=A.shape[0]) % q
    b_prime = (A.dot(f_s) + e) % q
    return (A, b_prime), f_s


# -----------------------------
# 5) Encoding / Decoding (PDF §3.3.2 & (18)–(25))
# -----------------------------

def encode_q_from_c(c, Delta):
    """Generic embedding: Encode_q(c) = Δ * c (Eq. (18))."""
    return (Delta * c).astype(np.int64)


def encode_q_bit(m, q):
    """Bit embedding (Eq. (19)): Encode_q(m) = m * floor(q/2), m in {0,1}."""
    return (int(m) * (q // 2)) % q


def round_to_Delta(t, Delta):
    """Êncode^ = Δ * round(t / Δ)  (Eq. (23))."""
    return int(Delta * np.round(t / float(Delta)))


def decode_q_bit(Ehat, q):
    """Inverse of bit embedding: decide 0 vs 1 by midpoint threshold."""
    Ehat = int(Ehat) % q
    # Decide by closeness to 0 vs q/2
    d0 = min(Ehat, (q - Ehat))
    d1 = min((Ehat - q//2) % q, (q - (Ehat - q//2) % q))
    return 0 if d0 <= d1 else 1


# -----------------------------
# 6) Encryption (PDF §3.3.2):
#     Sample r_c, e1, e2 ~ chi
#     u = A^T r_c + e1
#     v = <b', r_c> + e2 + Encode_q(c)
# -----------------------------

def encrypt(PK, c_embed, q, rc_sampler, chi_sampler):
    A, b_prime = PK
    n = A.shape[1]
    rc = rc_sampler(size=n) % q
    e1 = chi_sampler(size=n) % q
    e2 = int(chi_sampler(size=1)[0] % q)
    u = (A.T.dot(rc) + e1) % q
    v = (int(b_prime.dot(rc)) + e2 + int(np.sum(c_embed) % q)) % q
    return (u, v), rc


# -----------------------------
# 7) Decryption (PDF §3.3.3):
#     t = v - <u, f(s)> = Encode_q(c) + η  with  η = e2 + <rc,e> - <e1, f(s)>
#     Êncode = Round_Δ(t)
#     ĉ = Decode_q(Êncode)
# -----------------------------

def decrypt(CT, f_s, Delta, q):
    (u, v) = CT
    t = (int(v) - int(u.dot(f_s))) % q
    # symmetric representative in (-(q/2), q/2]
    t_centered = t if t <= q // 2 else t - q
    Ehat = round_to_Delta(t_centered, Delta) % q
    return Ehat, t_centered


# -----------------------------
# 8) Convenience: end-to-end bit demo
# -----------------------------

def demo_bit_flow(A, s, I, alphas, q, chi_sampler, rc_sampler, m_bit, Delta=None, ring="negacyclic"):
    if Delta is None:
        Delta = q // 2  # standard for single bit
    PK, SK = keygen(A, s, I, alphas, q, chi_sampler, ring=ring)
    c_embed = encode_q_bit(m_bit, q)
    (u, v), rc = encrypt(PK, c_embed, q, rc_sampler, chi_sampler)
    Ehat, t_centered = decrypt((u, v), SK, Delta, q)
    m_hat = decode_q_bit(Ehat, q)
    return {
        "PK": PK,
        "SK": SK,
        "cipher": (u, v),
        "Ehat": Ehat,
        "t_centered": t_centered,
        "m_in": int(m_bit),
        "m_out": int(m_hat),
    }


# -----------------------------
# 9) Optional: diagnostic to check |η|_∞ < Δ/2 condition (Eq. (24))
# -----------------------------

def eta_margin_ok(CT, f_s, Delta, q):
    (u, v) = CT
    t = (int(v) - int(u.dot(f_s))) % q
    t_centered = t if t <= q // 2 else t - q
    return abs(t_centered) < (Delta / 2.0)

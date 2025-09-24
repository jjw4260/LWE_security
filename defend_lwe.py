# defend_lwe.py

import numpy as np
from scipy.signal import fftconvolve

"""
LWE (vector) baseline implementation
- No ring/negacyclic convolution
- Standard Regev-style public key: PK = (A, b=A s + e mod q), SK = s
- Encryption: u = A^T r + e1,  v = <b, r> + e2 + Encode_q(m)
- Decryption: t = v - <u, s>  ≈ Encode_q(m) + small noise
"""

# -----------------------------
# 0) Utilities
# -----------------------------
def mod_q(x, q):
    return np.mod(x, q).astype(np.int64)


# -----------------------------
# 1) Secret sampling (s)
#    Sparse {0,1}^n with Hamming weight h (typical for "small" secrets)
# -----------------------------
def sample_secret_sparse_binary(n, q, h=3, rng=None):
    rng = np.random if rng is None else rng
    s = np.zeros(n, dtype=np.int64)
    ones = rng.choice(n, size=h, replace=False)
    s[ones] = 1
    return s % q


# -----------------------------
# 2) Noise sampler helper examples
# -----------------------------
def gauss_rounded_sigma(sigma):
    """Return a callable chi_sampler(size) ~ rounded N(0, sigma^2)."""
    rng = np.random.RandomState()
    def _chi(size):
        return np.round(rng.normal(loc=0.0, scale=sigma, size=size)).astype(np.int64)
    return _chi


def uniform_small(B):
    """Return a callable chi_sampler(size) ~ Uniform{-B,...,B}."""
    rng = np.random.RandomState()
    def _chi(size):
        return rng.randint(-B, B+1, size=size).astype(np.int64)
    return _chi


# -----------------------------
# 3) Key Generation (standard LWE)
#     b = A s + e  (no Maclaurin, no ring)
# -----------------------------
def keygen_lwe(A, s, q, chi_sampler):
    m = A.shape[0]
    e = chi_sampler(size=m) % q
    b = (A.dot(s) + e) % q
    PK = (A, b)
    SK = s % q
    return PK, SK


# -----------------------------
# 4) Encoding / Decoding
# -----------------------------
def encode_q_from_c(c, Delta):
    """Generic embedding: Encode_q(c) = Δ * c (vector or scalar)."""
    if np.isscalar(c):
        return int(Delta * int(c))
    return (Delta * c).astype(np.int64)


def encode_q_bit(m, q):
    """Bit embedding: 0 -> 0, 1 -> floor(q/2)."""
    return (int(m) * (q // 2)) % q


def round_to_Delta_scalar(t, Delta):
    """Êncode = Δ * round(t/Δ) for a scalar t."""
    return int(Delta * np.round(t / float(Delta)))


def decode_q_bit(Ehat, q):
    """Decode bit by threshold around q/4 and 3q/4 (simple midpoint rule)."""
    Ehat = Ehat % q
    return 1 if Ehat >= (q // 2) else 0


# -----------------------------
# 5) Encryption (standard LWE / Regev-style)
#     u = A^T r + e1
#     v = <b, r> + e2 + Encode_q(m)
# -----------------------------
def encrypt_lwe(PK, m_embed, q, rc_sampler, chi_sampler):
    A, b = PK
    n = A.shape[1]
    r = rc_sampler(size=n) % q
    e1 = chi_sampler(size=n) % q
    e2 = int(chi_sampler(size=1)[0] % q)

    u = (A.T.dot(r) + e1) % q
    v = (int(b.dot(r)) + e2 + (int(m_embed) % q)) % q
    return (u, v), r


# -----------------------------
# 6) Decryption (standard LWE)
#     t = v - <u, s>  ≡ Encode_q(m) + (e2 + <r, e> - <e1, s>)  (mod q)
#     Then round to nearest multiple of Δ and decode
# -----------------------------
def decrypt_lwe(CT, s, Delta, q):
    u, v = CT
    t = (int(v) - int(u.dot(s))) % q
    # map to symmetric interval around 0
    t_centered = t if t <= q // 2 else t - q
    Ehat = round_to_Delta_scalar(t_centered, Delta) % q
    return Ehat, t_centered


# -----------------------------
# 7) Convenience: end-to-end bit demo
# -----------------------------
def demo_bit_flow_lwe(A, s, q, chi_sampler, rc_sampler, m_bit, Delta=None):
    if Delta is None:
        Delta = q // 2  # for 1-bit messages
    PK, SK = keygen_lwe(A, s, q, chi_sampler)
    m_embed = encode_q_bit(m_bit, q)
    CT, r = encrypt_lwe(PK, m_embed, q, rc_sampler, chi_sampler)
    Ehat, t_centered = decrypt_lwe(CT, SK, Delta, q)
    m_hat = decode_q_bit(Ehat, q)
    return {
        "PK": PK,
        "SK": SK,
        "cipher": CT,
        "Ehat": Ehat,
        "t_centered": t_centered,
        "m_in": int(m_bit),
        "m_out": int(m_hat),
    }


# -----------------------------
# 8) Diagnostics (optional): residual dispersion check
# -----------------------------
def residual_std_check_lwe(a_vec, b_scalar, s, q, rng=None):
    """
    Compare dispersion of <a, s> - b with small perturbations of a.
    Intended for sanity check that b ≈ <a, s> + small noise (mod q).
    """
    rng = np.random if rng is None else rng
    r = []
    for _ in range(128):
        a = mod_q(a_vec + rng.randint(-2, 3, size=a_vec.shape), q)
        rs = (int(np.dot(a, s)) - int(b_scalar)) % q
        r.append(rs)
    r = np.array(r, dtype=np.float64)
    return float(r.std())


def f_of_s_lwe(s, I, alphas, q, rng=None):
    s = mod_q(s, q)
    assert len(I) == len(alphas), "I and alphas must have same length"
    acc = np.zeros_like(s, dtype=np.int64)
    for a, i in zip(alphas, I):
        # For LWE, s^i is s multiplied by itself i times (vector power)
        spow = s.copy()
        for _ in range(i-1):
            spow = (spow * s) % q
        acc = (acc + int(a) * spow) % q
    return acc


def gen_defended_samples_lwe_scrambled(A, s, chi_sampler, I, alphas, q,
                                       rng=None, p_minus=0.5):
    rng = np.random.RandomState() if rng is None else rng
    A = np.asarray(A, dtype=np.int64) % q
    m, n = A.shape

    s_mac = f_of_s_lwe(s, I, alphas, q)

    B = np.zeros((m, n), dtype=np.int64)
    for i in range(m):
        perm_i, sign_i = _perm_sign(n, rng, p_minus=p_minus)

        a_i = A[i]
        a_i_prime = _apply_perm_sign(a_i, perm_i, sign_i, q)
        s_i_prime = _apply_perm_sign(s_mac, perm_i, sign_i, q)

        prod = np.dot(a_i_prime, s_i_prime) % q  # LWE: vector dot product
        e_i = chi_sampler(size=n) % q  # noise per coefficient
        B[i] = (prod + e_i) % q

    return B  # shape (m, n)


def _perm_sign(n, rng, p_minus=0.5):
    perm = rng.permutation(n)
    signs = np.where(rng.random(n) < p_minus, -1, 1).astype(np.int64)
    return perm, signs


def _apply_perm_sign(x, perm, signs, q):
    return (x * signs)[perm] % q

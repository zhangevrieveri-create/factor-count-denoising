"""A : 1( , (b) ), 3(b)( ), 4( : )."""
import numpy as np
rng = np.random.default_rng(1)
# ---- 1 ----
d, k, tau, sig = 12, 4, 0.3, 0.25
L = rng.standard_normal((d, k)) * np.array([3, 1, 0.7, 0.5])
ell = np.sort(np.linalg.eigvalsh(L @ L.T))[::-1][:k]; c = tau**2 + sig**2
Sig = L @ L.T + tau**2 * np.eye(d); J = Sig @ np.linalg.inv(Sig + sig**2 * np.eye(d))
mu = np.sort(np.linalg.eigvalsh((J + J.T) / 2))[::-1]
mu_f = np.r_[(ell + tau**2) / (ell + c), np.full(d - k, tau**2 / c)]
g = mu[:-1] - mu[1:]
g_f = np.r_[sig**2 * (1 / (ell[1:] + c) - 1 / (ell[:-1] + c)), sig**2 * (1 / c - 1 / (ell[-1] + c)), np.zeros(d - k - 1)]
print(" 1 %.2e %.2e" % (abs(mu - mu_f).max(), abs(g - g_f).max()))
bad = 0
for _ in range(20000):
    kk = rng.integers(1, 7); el = np.sort(rng.exponential(5, kk))[::-1]; t2, s2 = rng.uniform(0.01, 1, 2); cc = t2 + s2
    if el[-1] <= cc: continue
    gg = np.r_[s2 * (1 / (el[1:] + cc) - 1 / (el[:-1] + cc)), s2 * (1 / cc - 1 / (el[-1] + cc))]
    bad += (np.argmax(gg) != kk - 1)
print(" 1(b) 2 ", bad)
# ---- 3(b) ----
lam = np.sort(rng.exponential(1, 9))[::-1]
def pos(s): m = lam / (lam + s**2); return int(np.argmax(m[:-1] - m[1:]) + 1)
print(" 3(b) σ→0:", pos(1e-4), " ", int(np.argmax(1 / lam[1:] - 1 / lam[:-1]) + 1), "| σ→∞:", pos(1e4), " ", int(np.argmax(lam[:-1] - lam[1:]) + 1))
# ---- 4: U , X = A U + tau eps ----
d, k, tau, sig = 5, 2, 0.15, 0.25; c = tau**2 + sig**2
A, _ = np.linalg.qr(rng.standard_normal((d, k))); P = A @ A.T
w = np.array([0.5, 0.5]); M = np.array([[1.0, 0.3], [-1.0, -0.2]]); s0 = 0.6   # : M[i], s0^2 I
def direct(y):
    # X | i ~ N(A M_i, s0^2 P + tau^2 I); Y | i ~ N(A M_i, S_i), S_i = s0^2 P + c I
    Sx = s0**2 * P + tau**2 * np.eye(d); Sy = Sx + sig**2 * np.eye(d); Si = np.linalg.inv(Sy)
    lw = np.array([np.log(w[i]) - 0.5 * (y - A @ M[i]) @ Si @ (y - A @ M[i]) for i in range(2)]); pw = np.exp(lw - lw.max()); pw /= pw.sum()
    mi = np.array([A @ M[i] + Sx @ Si @ (y - A @ M[i]) for i in range(2)]); Ci = Sx - Sx @ Si @ Sx
    m = pw @ mi; C = Ci + sum(pw[i] * np.outer(mi[i] - m, mi[i] - m) for i in range(2))
    return C / sig**2
def formula(y):
    u = A.T @ y; v = s0**2 + c   # rho*phi_c N(M_i, v I)
    lw = np.array([np.log(w[i]) - 0.5 * ((u - M[i])**2).sum() / v for i in range(2)]); pw = np.exp(lw - lw.max()); pw /= pw.sum()
    sc = np.array([-(u - M[i]) / v for i in range(2)]); s = pw @ sc
    H = -np.eye(k) / v + sum(pw[i] * np.outer(sc[i], sc[i]) for i in range(2)) - np.outer(s, s)
    return A @ (np.eye(k) + sig**2 * H) @ A.T + tau**2 / c * (np.eye(d) - P), H
err = 0; viol = 0
for _ in range(2000):
    y = A @ rng.normal(0, 1.5, k) + 0.3 * rng.standard_normal(d); Jf, H = formula(y); err = max(err, abs(direct(y) - Jf).max())
    e = np.sort(np.linalg.eigvalsh(Jf))[::-1]; Hc = np.abs(np.linalg.eigvalsh(H)).max()
    if c * Hc < 1 / 3: viol += (np.argmax(e[:-1] - e[1:]) + 1 != k)
print(" 4 %.2e; cH<1/3 k %d" % (err, viol))

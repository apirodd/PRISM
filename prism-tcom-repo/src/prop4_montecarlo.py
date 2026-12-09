"""
prop4_montecarlo.py - Monte Carlo check of Proposition 4 at W = 32 (Table "Monte Carlo check of Prop. 4").

1. White noise: one Doppler mode u_t = exp(j omega t)/sqrt(W) with energy theta * nu, nu = D sigma^2,
   400 windows per (D, theta); eigenvalue, overlap and lag-one ratio against the spiked-model limits.
2. Coloured noise: AR(1) noise in time with coefficient a, W = 32, D = 256, theta = 2, 300 windows,
   first with a simple tail mean, then with the estimator of prism_denoise (noise_tail, bbp).
The three experiments share one random generator (seed 0) in this order, as in the original run,
so the CSV files are reproduced exactly.

USE: python3 -I prop4_montecarlo.py OUT_DIR
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism_denoise import noise_tail, bbp


def trial(W, D, theta, rng, omega=0.3):
    u = np.exp(1j * omega * np.arange(W)) / np.sqrt(W)
    c = (rng.standard_normal(D) + 1j * rng.standard_normal(D)); c *= np.sqrt(theta * D) / np.linalg.norm(c)
    N = (rng.standard_normal((W, D)) + 1j * rng.standard_normal((W, D))) / np.sqrt(2)
    X = np.outer(u, c) + N
    lam, U = np.linalg.eigh(X @ X.conj().T); l1, uh = lam[-1] / D, U[:, -1]
    ov = abs(uh.conj() @ u) ** 2
    lag1 = np.sum(uh[1:] * uh[:-1].conj()); lag1_true = np.sum(u[1:] * u[:-1].conj())
    return l1, ov, abs(lag1) / abs(lag1_true)


def _coloured(W, D, theta, a, rng, omega=0.3):
    u = np.exp(1j * omega * np.arange(W)) / np.sqrt(W)
    c = (rng.standard_normal(D) + 1j * rng.standard_normal(D)); c *= np.sqrt(theta * D) / np.linalg.norm(c)
    E = (rng.standard_normal((W, D)) + 1j * rng.standard_normal((W, D))) / np.sqrt(2)
    N = np.empty_like(E); N[0] = E[0]
    for t in range(1, W): N[t] = a * N[t - 1] + np.sqrt(1 - a * a) * E[t]
    return u, np.outer(u, c) + N, N


def trial_col(W, D, theta, a, rng):
    u, X, N = _coloured(W, D, theta, a, rng)
    lam, U = np.linalg.eigh(X @ X.conj().T)
    nv_hat = lam[:W // 2].mean() / D
    l1, uh = lam[-1] / D, U[:, -1]
    lag1_ratio = abs(np.sum(uh[1:] * uh[:-1].conj())) / abs(np.sum(u[1:] * u[:-1].conj()))
    noise_lag1 = abs(np.mean(np.sum(N[1:] * N[:-1].conj(), 1))) / D
    return nv_hat, l1, abs(uh.conj() @ u) ** 2, lag1_ratio, noise_lag1


def trial_col2(W, D, theta, a, rng):
    u, X, _ = _coloured(W, D, theta, a, rng)
    lam, U = np.linalg.eigh(X @ X.conj().T); lam, U = lam[::-1], U[:, ::-1]
    nv = noise_tail(lam, D)
    th, cos2 = bbp(np.array([lam[0] / nv]), W / D)
    return nv / D, th[0], cos2[0], abs(U[:, 0].conj() @ u) ** 2


def main(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0); W = 32; rows = []
    for D in (64, 256, 1024):
        c = W / D
        for theta in (0.5, 1, 2, 5, 20):
            if theta <= np.sqrt(c): continue
            r = np.array([trial(W, D, theta, rng) for _ in range(400)])
            ell_th = (1 + theta) * (1 + c / theta); cos2_th = (1 - c / theta ** 2) / (1 + c / theta)
            rows.append((D, round(c, 3), theta, ell_th, r[:, 0].mean(), cos2_th, r[:, 1].mean(), r[:, 1].std(), r[:, 2].mean()))
    T = pd.DataFrame(rows, columns=['D', 'c', 'theta', 'ell_theory', 'ell_mc', 'cos2_theory', 'cos2_mc', 'cos2_sd', 'lag1_ratio_mc'])
    print(T.round(3).to_string(index=False))
    rows = [(a, *np.array([trial_col(32, 256, 2.0, a, rng) for _ in range(300)]).mean(0)) for a in (0.0, 0.3, 0.6, 0.9)]
    print(pd.DataFrame(rows, columns=['ar1', 'nv_hat', 'ell', 'cos2', 'lag1_ratio', 'noise_lag1']).round(3).to_string(index=False))
    rows = [(a, *np.array([trial_col2(32, 256, 2.0, a, rng) for _ in range(300)]).mean(0)) for a in (0.0, 0.3, 0.6, 0.9)]
    C = pd.DataFrame(rows, columns=['ar1', 'nu_hat_over_nu', 'theta_hat', 'cos2_hat', 'cos2_true_overlap'])
    print(C.round(3).to_string(index=False))
    T.to_csv(os.path.join(out, 'prop4_mc_white.csv'), index=False, float_format='%.4f')
    C.to_csv(os.path.join(out, 'prop4_mc_coloured.csv'), index=False, float_format='%.4f')


if __name__ == '__main__':
    main(sys.argv[1])

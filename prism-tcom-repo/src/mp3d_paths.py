"""
mp3d_paths.py — uso della cache dei cammini prodotta da mp3d_generate.generate(save_paths=True).

  load_paths(path)                    -> oggetto con i cammini per ancora
  anchor_channel(P, i)                -> (a_full, tau, dep) dell'ancora i, nel formato di synth_csi_window
  resynthesize(P, V, noise_rel, seed) -> finestre (N, W, D) per velocita' arbitrarie V (N,3): NESSUN ray tracing
  check_against_windows(P, npz)       -> canarino: la risintesi col modello 'zone' riproduce le finestre salvate
  theory_check(P, npz)                -> predizioni teoriche (prism_theory) vs coefficienti misurati, sui cammini reali
"""
import numpy as np
from sionna_semantic import synth_csi_window


class Paths:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        for k in d.files: setattr(self, k, d[k])
        self.n_bs = int(self.n_bs); self.ant_per_bs = int(self.ant_per_bs); self.n_sub = int(self.n_sub)
        self.W = int(self.W); self.fc = float(self.fc); self.noise_rel = float(self.noise_rel)
        self.N = len(self.ptr) - 1
        self.ztype = np.array([str(z) for z in self.ztype])

def load_paths(path):
    return Paths(path)

def anchor_channel(P, i):
    sl = slice(int(P.ptr[i]), int(P.ptr[i + 1])); K = sl.stop - sl.start
    a_full = np.zeros((P.n_bs * P.ant_per_bs, K), complex)
    ap = P.ap[sl].astype(int)
    for j in range(K):
        a_full[ap[j] * P.ant_per_bs:(ap[j] + 1) * P.ant_per_bs, j] = P.a[sl.start + j]
    return a_full, P.tau[sl].astype(float), P.dep[sl].astype(float)

def resynthesize(P, V, noise_rel=None, seed=0, idx=None):
    """Finestre per le velocita' V (una per ancora). noise_rel=None usa quello del benchmark; 0 = senza rumore."""
    noise_rel = P.noise_rel if noise_rel is None else noise_rel
    rng = np.random.default_rng(seed)
    idx = np.arange(P.N) if idx is None else np.asarray(idx)
    out = np.empty((len(idx), P.W, P.n_bs * P.ant_per_bs * P.n_sub), np.complex64)
    for k, i in enumerate(idx):
        a, tau, dep = anchor_channel(P, i)
        H = synth_csi_window(a, tau, dep, np.asarray(V[i], float), fc=P.fc, n_sub=P.n_sub, W=P.W)
        if noise_rel > 0:
            H = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * noise_rel * np.abs(H).mean()
        out[k] = H
    return out

def check_against_windows(P, windows_npz, n=40, seed=0):
    """La risintesi SENZA rumore col modello 'zone' deve coincidere con le finestre salvate a meno
    del rumore del benchmark (errore relativo atteso ~ sqrt(2)*noise_rel*E|H|/rms|H| ~ 0.04)."""
    d = np.load(windows_npz, allow_pickle=True)
    assert len(d['ztype']) == P.N and (np.array([str(z) for z in d['ztype']]) == P.ztype).all(), 'cammini e finestre disallineati'
    idx = np.random.default_rng(seed).choice(P.N, min(n, P.N), replace=False)
    H = resynthesize(P, P.vel_zone, noise_rel=0, idx=idx)
    X = d['windows'][idx]
    err = np.linalg.norm((X - H).reshape(len(idx), -1), axis=1) / np.linalg.norm(H.reshape(len(idx), -1), axis=1)
    exp = np.sqrt(2) * P.noise_rel * np.abs(H).mean((1, 2)) / np.sqrt((np.abs(H) ** 2).mean((1, 2)))
    print(f'[paths] canarino: errore relativo mediano {np.median(err):.4f} (atteso dal solo rumore {np.median(exp):.4f}), max {err.max():.4f}')
    assert np.median(err) < 1.5 * np.median(exp) + 0.01 and err.max() < 0.15, 'la risintesi NON riproduce le finestre salvate'
    return float(np.median(err)), float(np.median(exp))

def theory_check(P, windows_npz, max_anchors=400, seed=0):
    """Coefficienti misurati sulle finestre salvate (modello 'zone') vs predizioni di prism_theory
    calcolate dai cammini tracciati. Ritorna le righe (una per ancora) e stampa la tabella."""
    from prism_theory import exact_gram, predict_L0, predict_L1, predict_L2, table_coefficients, NAMES
    from exp_axis1 import feats
    d = np.load(windows_npz, allow_pickle=True)
    assert len(d['ztype']) == P.N, 'cammini e finestre disallineati'
    idx = np.sort(np.random.default_rng(seed).choice(P.N, min(max_anchors, P.N), replace=False))
    rows = []
    for i in idx:
        a, tau, dep = anchor_channel(P, i)
        X = d['windows'][i].astype(complex)
        G0, w, M = exact_gram(a, tau, dep, P.vel_zone[i], W=P.W, fc=P.fc, n_sub=P.n_sub)
        pw = np.real(np.diag(M))
        D = X.shape[1]
        # rumore del benchmark: sigma^2 = 2 (noise_rel * E|H|)^2, con E|H| della finestra senza rumore
        mean_abs = np.abs(synth_csi_window(a, tau, dep, P.vel_zone[i], fc=P.fc, n_sub=P.n_sub, W=P.W)).mean()
        nv = D * 2 * (P.noise_rel * mean_abs) ** 2
        meas = dict(zip(NAMES, feats(X)))
        L0 = predict_L0(G0, nv); L1 = predict_L1(w, pw, nv, P.W); L2 = predict_L2(w, pw, nv)
        rows.append(dict(ztype=P.ztype[i], speed=float(np.linalg.norm(P.vel_zone[i])), snr_db=L2['snr_db'],
                         offdiag=1 - np.sum(pw ** 2) / np.sum(np.abs(M) ** 2),
                         **{f'meas_{k}': meas[k] for k in NAMES},
                         **{f'L0_{k}': L0[k] for k in L0}, **{f'L1_{k}': L1[k] for k in L1},
                         L2_delta=L2['delta'], L2_mu=L2['mu']))
    summary = table_coefficients(rows)
    return rows, summary

"""
wh_features.py — LIVELLO 2: fondare la lettura della mobilita' di PRISM sul
predittore di Wiener-Hopf di WARDEN (Piroddi, Kanakis, Opoku Agyeman, IEEE Access 2026).

Idea: per ogni finestra X (W x D complessa) si costruisce una traiettoria locale a bassa
dimensione z_t in R^d (proiezione sulle prime d PC *della finestra stessa* — stessi
autovettori del trucco di Gram delle feature statiche, zero training), e su di essa si
stima il predittore MMSE lineare di WARDEN, eq. (3):
        W* = R(1) (R(0) + eps I)^{-1},   R(tau) = 1/(N-tau) sum z_{t+tau} z_t^T
Da W* si estraggono i tre diagnostici cinematici supervision-free di WARDEN (Sez. III-C, V-C):
   PE    : errore di predizione lineare normalizzato  E||z_{t+1}-W* z_t|| / E||z_t||
   rho   : raggio spettrale di W*  (vicino a 1 = moto coerente/quasi-conservativo)
   resid : frazione di energia residua (non-linearita')  = PE^2 rispetto all'energia del passo
   |lam| : media dei moduli degli autovalori (WARDEN: e' il clustering dell'intero spettro
           vicino al cerchio unitario a leggere la cinematica, non il solo raggio)

Ablazione a TRE VIE, stessi split del paper (evaluate_rep di exp_axis1):
   (A) static(3) + PRISM-dyn(3)   = phi originale     -> 0.798 atteso (sanity)
   (B) static(3) + WH-dyn(3/4)    = phi con dinamica Wiener-Hopf
   (C) static(3) + PRISM-dyn + WH-dyn = entrambe (ridondanza/complementarita')
   + le sole dinamiche, ciascuna da sola, per la Fisher separability
Gira su Sionna (npz) e su DICHASUS (HC_FULL + label geometriche gia' in memoria).

USO Colab:
   from wh_features import run_wh_ablation_sionna, run_wh_ablation_dichasus
   run_wh_ablation_sionna("/content/drive/MyDrive/semantic_zones_dataset_v2.npz")
   run_wh_ablation_dichasus(HC_FULL, labels)   # vedi docstring in fondo
"""
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

D_LAT = 8          # dimensione latente locale, come d=8 in WARDEN
EPS_REL = 1e-4     # eps = 1e-4 * tr(R0)/d, esattamente WARDEN eq.(3)


# ------------------------------------------------------------------ WH core
def local_trajectory(X, d=D_LAT):
    """X: (W, D) complessa. Traiettoria z_t in R^d: proiezione dei W snapshot sulle
    prime d PC della finestra (via Gram WxW, stessi autovettori delle feature statiche).
    Real-stack per avere z reale come in WARDEN."""
    Xr = np.concatenate([X.real, X.imag], axis=1)              # (W, 2D)
    Xc = Xr - Xr.mean(0, keepdims=True)
    # SVD economica via Gram (W piccolo): Xc = U S V^T ; z = U S  (coordinate PC)
    G = Xc @ Xc.T                                               # (W, W)
    ev, U = np.linalg.eigh(G)
    idx = np.argsort(ev)[::-1][:d]
    U, ev = U[:, idx], np.clip(ev[idx], 0, None)
    z = U * np.sqrt(ev)[None, :]                                # (W, d)
    z /= (np.linalg.norm(z, axis=1).mean() + 1e-12)             # scala globale
    return z


def wiener_hopf(z):
    """WARDEN eq.(3): W* = R(1)(R(0)+eps I)^{-1}, con la stessa regolarizzazione."""
    N, d = z.shape
    R0 = (z.T @ z) / N
    R1 = (z[1:].T @ z[:-1]) / (N - 1)
    eps = EPS_REL * np.trace(R0) / d
    Wstar = R1 @ np.linalg.inv(R0 + eps * np.eye(d))
    return Wstar


def wh_features(X, d=D_LAT):
    """Ritorna [PE, rho, resid_frac, mean|lam|] per una finestra."""
    z = local_trajectory(X, d)
    Wst = wiener_hopf(z)
    pred = z[:-1] @ Wst.T
    err = z[1:] - pred
    PE = np.linalg.norm(err, axis=1).mean() / (np.linalg.norm(z, axis=1).mean() + 1e-12)
    lam = np.linalg.eigvals(Wst)
    rho = np.abs(lam).max()
    step = np.linalg.norm(z[1:] - z[:-1], axis=1) ** 2
    resid = (np.linalg.norm(err, axis=1) ** 2).sum() / (step.sum() + 1e-12)
    return np.array([PE, rho, resid, np.abs(lam).mean()], dtype=float)


def batch_wh(Wins, d=D_LAT):
    return np.stack([wh_features(w, d) for w in Wins])


# ------------------------------------------------------------------ PRISM features
# Uso DIRETTAMENTE feats() di exp_axis1.py (il codice del paper), cosi' la riga di
# controllo "static + PRISM-dyn" riproduce lo 0.798 byte-per-byte. Fallback: reimplementazione
# algebricamente identica (verificata contro exp_axis1) se il modulo non e' importabile.
try:
    from exp_axis1 import feats as _feats_paper
    def prism_features(Wins):
        F6 = np.stack([_feats_paper(w, use_dyn=True) for w in Wins])
        return F6[:, :3], F6[:, 3:]
    _PRISM_SRC = "exp_axis1.feats (codice del paper)"
except Exception:
    _PRISM_SRC = "reimplementazione locale (identica a exp_axis1.feats)"
    def prism_features(Wins):
        stat, dyn = [], []
        for X in Wins:
            P = np.abs(X) ** 2
            kappa = (P.max(1) / (P.sum(1) + 1e-12)).mean()
            Xc = X - X.mean(0, keepdims=True)
            w = np.clip(np.linalg.eigvalsh((Xc @ Xc.conj().T) / (X.shape[0] - 1)).real, 0, None)
            p = w / (w.sum() + 1e-12); effr = np.exp(-np.sum(p * np.log(p + 1e-12)))
            stat.append([kappa, effr, w.max() / (w.sum() + 1e-12)])
            cc = [np.abs(np.vdot(X[t], X[t+1])) / (np.linalg.norm(X[t]) * np.linalg.norm(X[t+1]) + 1e-12)
                  for t in range(len(X) - 1)]
            Xr = np.concatenate([X.real, X.imag], 1); Xr = Xr - Xr.mean(0, keepdims=True)
            sv = np.linalg.svd(Xr, compute_uv=False)
            dyn.append([1 - np.mean(cc),
                        np.mean([np.linalg.norm(X[t+1] - X[t]) for t in range(len(X) - 1)]) / (np.mean(np.linalg.norm(X, axis=1)) + 1e-9),
                        sv[0] ** 2 / (np.sum(sv ** 2) + 1e-12)])
        return np.array(stat), np.array(dyn)


# ------------------------------------------------------------------ eval (identico a evaluate_rep)
def _splits(y, n_splits=5, test_frac=0.3, seed=0):
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_frac, random_state=seed)
    return list(sss.split(np.zeros(len(y)), y))


def _eval(Z, y, splits):
    """IDENTICO al classificatore del paper (exp_axis1.evaluate_rep / dichasus_validation.run_dichasus):
    StandardScaler + LogisticRegression(max_iter=2000, class_weight='balanced')."""
    accs = []
    for tr, te in splits:
        sc = StandardScaler().fit(Z[tr])
        clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(sc.transform(Z[tr]), y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(Z[te]))))
    return np.mean(accs), np.std(accs)


def _fisher(Z, y):
    """Fisher discriminant ratio medio per feature (tra-classe/entro-classe)."""
    out = []
    for j in range(Z.shape[1]):
        v = Z[:, j]; mu = v.mean()
        b = sum((v[y == c].mean() - mu) ** 2 * (y == c).sum() for c in np.unique(y)) / len(v)
        w = sum(v[y == c].var() * (y == c).sum() for c in np.unique(y)) / len(v)
        out.append(b / (w + 1e-12))
    return np.array(out)


def three_way_ablation(Wins, y, tag=""):
    stat, pdyn = prism_features(Wins)
    wh = batch_wh(Wins)
    splits = _splits(y)
    rows = [
        ("static only (3)",                       stat),
        ("PRISM-dyn only (3): delta,mu,eta",       pdyn),
        ("WH-dyn only (4): PE,rho,resid,|lam|",    wh),
        ("static + PRISM-dyn  [phi originale]",    np.hstack([stat, pdyn])),
        ("static + WH-dyn     [phi Wiener-Hopf]",  np.hstack([stat, wh])),
        ("static + PRISM-dyn + WH-dyn [tutte]",    np.hstack([stat, pdyn, wh])),
    ]
    print(f"\n===== ABLAZIONE A TRE VIE {tag} (bal.acc, {len(splits)} split appaiati) =====")
    for name, Z in rows:
        m, s = _eval(Z, y, splits)
        print(f"{name:42s} {m:.3f} ± {s:.3f}")
    print("\n-- Fisher separability per feature --")
    fp = _fisher(pdyn, y); fw = _fisher(wh, y)
    print(f"PRISM-dyn  delta={fp[0]:.2f}  mu={fp[1]:.2f}  eta={fp[2]:.2f}")
    print(f"WH-dyn     PE={fw[0]:.2f}  rho={fw[1]:.2f}  resid={fw[2]:.2f}  |lam|={fw[3]:.2f}")
    print("\n-- correlazioni PRISM-dyn vs WH-dyn (leggono la stessa fisica?) --")
    C = np.corrcoef(np.hstack([pdyn, wh]).T)[:3, 3:]
    for i, n in enumerate(["delta", "mu", "eta"]):
        print(f"{n:6s} vs [PE,rho,resid,|lam|] = {np.round(C[i], 2)}")
    return {"stat": stat, "pdyn": pdyn, "wh": wh}


# ------------------------------------------------------------------ entry points
def run_wh_ablation_sionna(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    Wins, T = d["windows"], d["ztype"]
    classes = sorted(set(map(str, T)))
    y = np.array([classes.index(str(s)) for s in T])
    return three_way_ablation(Wins, y, tag="SIONNA")


def run_wh_ablation_dichasus(Wins, y):
    """Wins: (N, W, D) complesso = le finestre DICHASUS gia' costruite da
    dichasus_validation.build_windows (le stesse di §VII); y: label geometriche 0/1/2."""
    return three_way_ablation(np.asarray(Wins), np.asarray(y), tag="DICHASUS")

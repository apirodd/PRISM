import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

# 8 antenne per array (da spec.json) - ordine per-array, come Sionna ordinava per-BS
ARR_ANT = {'A': [6,2,16,18,28,5,10,14], 'B': [24,8,22,15,30,26,21,25],
           'C': [3,7,1,12,0,13,31,29],  'D': [20,11,9,27,19,4,23,17]}
ALL_ANT = sum(ARR_ANT.values(), [])   # 32 antenne


def zone_label_Lshape(pos):
    """Semantica geometrica area a L: 0=oriz, 1=vert, 2=gomito (raccordo col container). Da (x,y)."""
    x, y = pos[:, 0], pos[:, 1]
    lab = np.full(len(pos), -1, dtype=int)
    elbow = (x > -3.5) & (y > -8.5)
    horiz = (y > -8.0) & (x < -3.5)
    vert  = (y < -8.5) & (x > -3.5)
    lab[horiz] = 0; lab[vert] = 1; lab[elbow] = 2
    lab[lab == -1] = 0
    return lab


def feats_window(Hwin, use_dyn=True):
    """IDENTICHE a Sionna. Hwin: (W, D) complesso, D = antenne*sottoportanti concatenate.
       3 canale (kappa, rango eff., conc. spettrale via Gram WxW) + 3 mobilita'."""
    P = np.abs(Hwin)**2
    kappa = (P.max(1)/(P.sum(1)+1e-12)).mean()
    Hc = Hwin - Hwin.mean(0, keepdims=True)
    w = np.clip(np.linalg.eigvalsh((Hc @ Hc.conj().T)/(Hwin.shape[0]-1)).real, 0, None)
    p = w/(w.sum()+1e-12); effr = np.exp(-np.sum(p*np.log(p+1e-12)))
    chan = [kappa, effr, w.max()/(w.sum()+1e-12)]
    if not use_dyn:
        return np.array(chan)
    cc = [np.abs(np.vdot(Hwin[t], Hwin[t+1]))/(np.linalg.norm(Hwin[t])*np.linalg.norm(Hwin[t+1])+1e-12)
          for t in range(len(Hwin)-1)]
    Xr = np.concatenate([Hwin.real, Hwin.imag], 1); Xr = Xr - Xr.mean(0, keepdims=True)
    sv = np.linalg.svd(Xr, compute_uv=False)
    dyn = [1-np.mean(cc),
           np.mean([np.linalg.norm(Hwin[t+1]-Hwin[t]) for t in range(len(Hwin)-1)])/(np.mean(np.linalg.norm(Hwin,axis=1))+1e-9),
           sv[0]**2/(np.sum(sv**2)+1e-12)]
    return np.array(chan + dyn)


def build_windows(HC_full, POS, TIME, W=32, stride=16):
    """HC_full: (N, 32 antenne, n_sub) complesso. Segmenta per tempo in finestre di W campioni.
       Ogni istante: appiattisce (antenne x sottoportanti) -> vettore D = 32*n_sub (come Sionna)."""
    o = np.argsort(TIME)
    HC, POS, TIME = HC_full[o][:, ALL_ANT, :], POS[o], TIME[o]
    N, M, S = HC.shape; D = M*S
    HCflat = HC.reshape(N, D)                       # (N, 32*n_sub) appiattito antenne-major
    dt = np.diff(TIME, prepend=TIME[0])
    Wins, Xraw, POSwin, SPD = [], [], [], []
    for s in range(0, N-W, stride):
        sl = slice(s, s+W)
        if np.median(dt[sl]) > 0.2:
            continue
        Hwin = HCflat[sl]                           # (W, D)
        Wins.append(Hwin)
        Xraw.append(np.concatenate([Hwin.mean(0).real, Hwin.mean(0).imag]))
        seg = POS[sl]; POSwin.append(seg.mean(0))
        SPD.append(np.linalg.norm(np.diff(seg, axis=0), axis=1).mean()/(np.median(dt[sl])+1e-9))
    return np.array(Wins), np.array(Xraw), np.array(POSwin), np.array(SPD)


def _eval(X, y, n_splits=5):
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.3, random_state=0)
    a = []
    for tr, te in sss.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(sc.transform(X[tr]), y[tr])
        a.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(X[te]))))
    return np.mean(a), np.std(a)


def run_dichasus(HC_full, POS, TIME, W=32, stride=16, n_splits=5):
    Wins, Xraw, POSwin, SPD = build_windows(HC_full, POS, TIME, W, stride)
    y = zone_label_Lshape(POSwin); names = {0:'oriz',1:'vert',2:'gomito'}
    print(f"finestre: {len(y)} | larghezza CSI: {Wins.shape[2]} | per classe: " +
          ", ".join(f"{names[c]}={int((y==c).sum())}" for c in [0,1,2]))

    Xraw_s = StandardScaler().fit_transform(Xraw)
    print("\n== R1-reale: dimensionalita' (TIPO di regione, 3 classi, chance 0.33) ==")
    print(f"{'dim':>6}{'bal.acc':>16}")
    for d in (256, 64, 16, 8, 4, 2):
        d = min(d, Xraw_s.shape[1], Xraw_s.shape[0]-1)
        Z = PCA(n_components=d, random_state=0).fit_transform(Xraw_s)
        a, s = _eval(Z, y, n_splits)
        print(f"{d:>6}{a:9.3f}±{s:.3f}")
    X6 = np.array([feats_window(Wins[i], True) for i in range(len(Wins))])
    X3 = np.array([feats_window(Wins[i], False) for i in range(len(Wins))])
    a6, s6 = _eval(X6, y, n_splits); a3, s3 = _eval(X3, y, n_splits)
    print(f"\n6 feature fisiche (canale+mobilita): bal.acc={a6:.3f}±{s6:.3f}")
    print(f"3 feature statiche (solo canale)   : bal.acc={a3:.3f}±{s3:.3f}")

    print("\n== R2-reale: ablation mobilita' ==")
    print(f"  con mobilita' (6): {a6:.3f}   |   senza (3): {a3:.3f}   |   Δ={a6-a3:+.3f}")
    asp, _ = _eval(SPD.reshape(-1,1), y, n_splits)
    print(f"  controllo: sola velocita' robot -> bal.acc={asp:.3f}")
    return dict(Wins=Wins, X6=X6, X3=X3, y=y, pos=POSwin, spd=SPD)


if __name__ == '__main__':
    rng = np.random.default_rng(0); N = 4000; S = 32
    POS = np.zeros((N,2)); half=N//2
    POS[:half,0]=np.linspace(-12,-2,half); POS[:half,1]=-5+rng.standard_normal(half)*0.4
    POS[half:,0]=-1+rng.standard_normal(N-half)*0.4; POS[half:,1]=np.linspace(-8,-13,N-half)
    TIME=np.arange(N)*0.0488
    HC=(rng.standard_normal((N,32,S))+1j*rng.standard_normal((N,32,S))).astype(np.complex64)
    run_dichasus(HC, POS, TIME, W=32, stride=16, n_splits=3)
    print("\n[OK] pipeline multi-sottoportante (omogenea a Sionna) gira")

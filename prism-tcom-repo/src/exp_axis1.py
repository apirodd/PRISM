import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit


def feats(H, use_dyn=True):
    P = np.abs(H)**2
    kappa = (P.max(1)/(P.sum(1)+1e-12)).mean()
    Hc = H - H.mean(0, keepdims=True)
    # trucco di Gram: autovalori non nulli di Hc^H Hc (DxD) == di Hc Hc^H (WxW), ma WxW e' minuscola
    w = np.clip(np.linalg.eigvalsh((Hc@Hc.conj().T)/(H.shape[0]-1)).real, 0, None)
    p = w/(w.sum()+1e-12); effr = np.exp(-np.sum(p*np.log(p+1e-12)))
    chan = [kappa, effr, w.max()/(w.sum()+1e-12)]
    if not use_dyn:
        return np.array(chan)
    cc = [np.abs(np.vdot(H[t], H[t+1]))/(np.linalg.norm(H[t])*np.linalg.norm(H[t+1])+1e-12)
          for t in range(len(H)-1)]
    Xr = np.concatenate([H.real, H.imag], 1); Xr = Xr - Xr.mean(0, keepdims=True)
    sv = np.linalg.svd(Xr, compute_uv=False)
    dyn = [1-np.mean(cc),
           np.mean([np.linalg.norm(H[t+1]-H[t]) for t in range(len(H)-1)])/(np.mean(np.linalg.norm(H, axis=1))+1e-9),
           sv[0]**2/(np.sum(sv**2)+1e-12)]
    return np.array(chan+dyn)


def evaluate_rep(Z, ylab, ypos, n_splits=5, seed=0):
    """Media +/- std su split stratificati. Coordinate: errore mediano e 90pct [m]."""
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.3, random_state=seed)
    accs, med, p90 = [], [], []
    for tr, te in sss.split(Z, ylab):
        sc = StandardScaler().fit(Z[tr]); Ztr, Zte = sc.transform(Z[tr]), sc.transform(Z[te])
        clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Ztr, ylab[tr])
        accs.append(balanced_accuracy_score(ylab[te], clf.predict(Zte)))
        reg = KNeighborsRegressor(n_neighbors=7, weights='distance').fit(Ztr, ypos[tr])
        e = np.linalg.norm(ypos[te]-reg.predict(Zte), axis=1)
        med.append(np.median(e)); p90.append(np.percentile(e, 90))
    return (np.mean(accs), np.std(accs)), (np.mean(med), np.std(med)), (np.mean(p90), np.std(p90))


def run_axis1(Wins, T, I, POS, dims=(256, 64, 16, 8, 4, 2), n_splits=5):
    ylab, ypos = T, POS.astype(float)
    Xraw = np.array([np.concatenate([Wins[i].mean(0).real, Wins[i].mean(0).imag]) for i in range(len(Wins))])
    Xmob = np.array([feats(Wins[i], use_dyn=True) for i in range(len(Wins))])
    Xnod = np.array([feats(Wins[i], use_dyn=False) for i in range(len(Wins))])
    Xraw_s = StandardScaler().fit_transform(Xraw)

    print("== Pareto: CSI-PCA (stessa rappresentazione per i due compiti) ==")
    print(f"{'dim':>6}{'sem.acc':>16}{'coord.med[m]':>16}{'coord.90[m]':>16}")
    rows = []
    full = min(Xraw_s.shape[1], Xraw_s.shape[0] - 1, 256)
    valid_dims = [x for x in dims if x <= full]
    for d in [full] + valid_dims:
        Z = PCA(n_components=min(d, Xraw_s.shape[1]), random_state=0).fit_transform(Xraw_s)
        (a, sa), (m, sm), (q, sq) = evaluate_rep(Z, ylab, ypos, n_splits)
        tag = f"{d}{'(full)' if d==full else ''}"
        print(f"{tag:>6}{a:8.3f}±{sa:.3f}{m:10.2f}±{sm:.2f}{q:10.2f}±{sq:.2f}")
        rows.append((d, a, sa, m, sm, q, sq))

    print("\n== Rappresentazione fisica a bassissima dimensione ==")
    for nome, X in [('canale+mobilita (6)', Xmob), ('SOLO canale (3) [ablation]', Xnod)]:
        (a, sa), (m, sm), (q, sq) = evaluate_rep(X, ylab, ypos, n_splits)
        print(f"{nome:28s} sem.acc={a:.3f}±{sa:.3f}  coord.med={m:.2f}±{sm:.2f} m  coord.90={q:.2f} m")
    return np.array(rows), Xmob, Xnod


if __name__ == '__main__':
    # collaudo su dati FINTI della forma reale: (546, 32, 1536) complesso
    rng = np.random.default_rng(0); N = 546
    T = np.array(['corridor']*250 + ['open']*117 + ['room']*98 + ['stairs']*81)
    I = np.array([0]*150+[1]*100+[4]*117+[2]*49+[3]*49+[5]*81)
    POS = rng.uniform(0, 30, (N, 2))
    Wins = (rng.standard_normal((N, 32, 1536)) + 1j*rng.standard_normal((N, 32, 1536))).astype(np.complex64)*0.1
    # inietto un po' di struttura per-tipo cosi' i numeri non sono degeneri
    for k, tp in enumerate(['corridor', 'open', 'room', 'stairs']):
        Wins[T == tp, :, k*8:(k+1)*8] += (1.0+k)*0.2
    run_axis1(Wins, T, I, POS, n_splits=3)
    print("\n[OK] la pipeline gira sulla forma reale senza errori")


def plot_pareto(rows, figpath='/content/drive/MyDrive/DSP_figs/axis1_pareto.pdf'):
    import matplotlib.pyplot as plt, os
    dims = rows[:, 0]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.3))
    ax1.errorbar(dims, rows[:, 1], yerr=rows[:, 2], fmt='o-', color='C0',
                 label='semantic accuracy')
    ax1.set_xscale('log', base=2); ax1.set_xlabel('representation dimension')
    ax1.set_ylabel('semantic balanced accuracy', color='C0'); ax1.set_ylim(0, 1.02)
    ax2 = ax1.twinx()
    ax2.errorbar(dims, rows[:, 3], yerr=rows[:, 4], fmt='s--', color='C3',
                 label='coordinate median error')
    ax2.set_ylabel('coordinate error [m]', color='C3')
    ax1.set_title('Semantic vs coordinate localization under compression')
    fig.tight_layout()
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    for e in ('pdf', 'png'):
        fig.savefig(figpath.replace('.pdf', '.'+e), bbox_inches='tight', dpi=200)
    print('saved', figpath); plt.show()

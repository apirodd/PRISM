"""
prism_theory.py — interpretazione fisica dei coefficienti PRISM e verifica numerica.

MODELLO (identico a sionna_semantic.synth_csi_window, cioe' al generatore del benchmark):
    h_t = sum_p c_p exp(j w_p t) + n_t,      t = 0..W-1
    c_p in C^D  = firma del cammino p (guadagni d'antenna (x) firma di ritardo)
    w_p        = 2 pi f_{D,p} / F_s,  f_{D,p} = v . d_p / lambda   (pulsazione Doppler per snapshot)
    n_t        = rumore bianco complesso, varianza sigma^2 per elemento

RISULTATI VERIFICATI QUI (vedi run_all):
  P1  Sufficienza. Nove coefficienti su dieci (tutti tranne kappa) sono funzioni ESATTE della
      matrice di Gram W x W della finestra,  G = E M E^H + N N^H + termini misti,
      con E[t,p] = exp(j w_p t) e M = Gram delle firme. La finestra entra nella classificazione
      solo attraverso le pulsazioni Doppler {w_p} e la Gram delle firme M.
  P2  Scattering incorrelato (WSSUS, M diagonale): G = P * Phi, Phi[t,s] = phi(t-s),
      phi(k) = sum_p w_p exp(j w_p k)  (funzione caratteristica dello spettro Doppler pesato
      in potenza). I coefficienti diventano funzionali dello SPETTRO DOPPLER e dell'SNR:
        delta = 1 - |phi(1)| * g/(1+g)                  ~ sigma_w^2/2      (spread Doppler)
        mu^2  = (2(1 - Re phi(1)) + 2/g)/(1 + 1/g)       ~ E[w^2]           (Doppler rms)
        rho_eff ~ 2 f_max T  (prodotto tempo-banda Doppler, spettro piatto = scattering 3D isotropo)
      con g = SNR per snapshot.
  P3  Wiener-Hopf. Per moto coerente gli autovalori di W* sono i fasori Doppler exp(+-j w_p).
      Il loro modulo e' la sovrapposizione fra modo temporale stimato e modo vero, data dalla
      transizione di fase BBP dei modelli a covarianza "spiked":
          |lambda| ~ (1 - c/th^2)/(1 + c/th),   th = W g / 2,   c = W/(2D),
      con soglia g* = sqrt(2/(W D)): sotto soglia il modo Doppler non e' separabile dal rumore.
      Per finestra statica (solo rumore) i quattro coefficienti WH assumono valori universali
      che dipendono solo da (W, d); raggio spettrale ~ sqrt(d/(W-1)).

USO:
    python3 prism_theory.py            # esegue la verifica e stampa le tabelle
    from prism_theory import run_all;  R = run_all(out_dir='...')   # salva anche i CSV
"""
import os, json
import numpy as np
from sionna_semantic import synth_csi_window
from exp_axis1 import feats as prism_feats          # [kappa, rho_eff, zeta, delta, mu, eta]
from wh_features import wh_features, local_trajectory, wiener_hopf

C0 = 299792458.0
NAMES = ['kappa', 'rho_eff', 'zeta', 'delta', 'mu', 'eta']


# ------------------------------------------------------------------ scenari di cammini
def upa_response(dirs, rows=2, cols=4):
    """Risposta di un array planare rows x cols a mezza lunghezza d'onda (piano y-z)."""
    y = np.repeat(np.arange(cols), rows); z = np.tile(np.arange(rows), cols)
    ph = np.pi * (np.outer(y, dirs[:, 1]) + np.outer(z, dirs[:, 2]))
    return np.exp(1j * ph)                                   # (rows*cols, P)

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def random_scene(rng, n_ap=None, paths=None, k_factor_db=None, spread=None):
    """Canale multi-AP con la STESSA struttura del generatore MP3D: ogni cammino appartiene
    a un AP (8 antenne), ha guadagno complesso, ritardo e direzione di partenza dall'UE.
    spread in (0,1]: 1 = direzioni isotrope 3D, piccolo = concentrate attorno a un asse."""
    n_ap = n_ap or int(rng.integers(2, 5))
    A, TAU, DEP = [], [], []
    axis = unit(rng.normal(size=3) * np.array([1, 1, 0.2]))
    for i in range(n_ap):
        P = paths or int(rng.integers(3, 40))
        s = spread if spread is not None else rng.uniform(0.15, 1.0)
        dep = unit(s * rng.normal(size=(P, 3)) + (1 - s) * axis * rng.choice([-1, 1], size=(P, 1)))
        arr = unit(rng.normal(size=(P, 3)))
        exc = np.sort(rng.exponential(30e-9, P)); exc[0] = 0.0
        tau = rng.uniform(10e-9, 80e-9) + exc
        kdb = k_factor_db if k_factor_db is not None else rng.uniform(-5, 12)
        pw = np.exp(-exc / 40e-9); pw[1:] *= (pw[0] / max(pw[1:].sum(), 1e-12)) / 10 ** (kdb / 10) if P > 1 else 1
        g = np.sqrt(pw) * np.exp(1j * rng.uniform(0, 2 * np.pi, P)) * rng.uniform(0.3, 1.0)
        a_ap = upa_response(arr) * g[None, :]                # (8, P)
        blk = np.zeros((8 * n_ap, P), complex); blk[8 * i:8 * i + 8] = a_ap
        A.append(blk); TAU.append(tau); DEP.append(dep)
    return np.concatenate(A, 1), np.concatenate(TAU), np.concatenate(DEP, 0)


# ------------------------------------------------------------------ quantita' esatte dal modello
def doppler_pulsations(dep, v, fc=3.5e9, Fs=None):
    lam = C0 / fc
    if Fs is None: Fs = max(200.0, 4.0 * np.linalg.norm(v) / lam)
    return 2 * np.pi * (dep @ v) / lam / Fs, Fs

def signature_gram(a, tau, fc=3.5e9, df=120e3, n_sub=32):
    """M[p,q] = sum_i c_p[i] conj(c_q[i]),  c_p = a[:,p] (x) exp(-j 2 pi f_k tau_p)."""
    fk = fc + (np.arange(n_sub) - n_sub / 2) * df
    dl = np.exp(-2j * np.pi * np.outer(fk, tau))             # (n_sub, P)
    return (a.T @ a.conj()) * (dl.T @ dl.conj())             # (P, P)

def exact_gram(a, tau, dep, v, W=32, **kw):
    """G0 = E M E^H: Gram W x W senza rumore, senza mai costruire la finestra D-dimensionale."""
    w, _ = doppler_pulsations(dep, v, kw.get('fc', 3.5e9))
    E = np.exp(1j * np.outer(np.arange(W), w))
    M = signature_gram(a, tau, kw.get('fc', 3.5e9), kw.get('df', 120e3), kw.get('n_sub', 32))
    return E @ M @ E.conj().T, w, M


# ------------------------------------------------------------------ predizioni
def _shape_from_gram(G, nv, W):
    """rho_eff, zeta, eta dalla Gram (rumore = nv * I in aspettativa)."""
    C = np.eye(W) - np.ones((W, W)) / W
    Gc = C @ (G + nv * np.eye(W)) @ C
    ev = np.clip(np.linalg.eigvalsh((Gc + Gc.conj().T) / 2).real, 0, None)
    p = ev / (ev.sum() + 1e-30)
    evr = np.clip(np.linalg.eigvalsh(Gc.real), 0, None)
    return np.exp(-np.sum(p * np.log(p + 1e-12))), ev.max() / ev.sum(), evr.max() / evr.sum()

def predict_L0(G0, nv):
    """Livello 0 — Gram esatta + rumore in aspettativa (nv = D sigma^2). Nessuna ipotesi."""
    W = len(G0); d0 = np.real(np.diag(G0)); off = np.diag(G0, 1)
    delta = 1 - np.mean(np.abs(off) / np.sqrt((d0[:-1] + nv) * (d0[1:] + nv)))
    mu = np.mean(np.sqrt(np.clip(d0[:-1] + d0[1:] - 2 * off.real + 2 * nv, 0, None))) / np.mean(np.sqrt(d0 + nv))
    re, ze, et = _shape_from_gram(G0, nv, W)
    return dict(rho_eff=re, zeta=ze, delta=delta, mu=mu, eta=et)

def predict_L1(w, pw, nv, W=32):
    """Livello 1 — scattering incorrelato: G = sum_p pw_p e_p e_p^H (Toeplitz). Dipende solo
    dallo spettro Doppler pesato in potenza {w_p, pw_p} e dal rumore."""
    E = np.exp(1j * np.outer(np.arange(W), w))
    return predict_L0((E * pw[None, :]) @ E.conj().T, nv)

def predict_L2(w, pw, nv):
    """Livello 2 — forme chiuse. g = SNR per snapshot = P / (D sigma^2)."""
    P = pw.sum(); q = pw / P; g = P / max(nv, 1e-30)
    phi1 = np.sum(q * np.exp(1j * w))
    wbar = np.angle(phi1)
    return dict(delta=1 - np.abs(phi1) * g / (1 + g),
                mu=np.sqrt((2 * (1 - phi1.real) + 2 / g) / (1 + 1 / g)),
                delta_small=np.sum(q * (w - wbar) ** 2) / 2,           # spread Doppler, senza rumore
                mu_small=np.sqrt(np.sum(q * w ** 2)), snr_db=10 * np.log10(g))


# ------------------------------------------------------------------ esperimento 1: P1, P2
def experiment_coefficients(n=600, noise_rel=0.03, seed=0, W=32):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, tau, dep = random_scene(rng)
        speed = rng.choice([rng.uniform(0.0, 0.3), rng.uniform(0.3, 1.6)])
        v = unit(rng.normal(size=3) * np.array([1, 1, 0.3])) * speed
        H = synth_csi_window(a, tau, dep, v, W=W)
        sig = noise_rel * np.abs(H).mean()                       # come nel generatore
        Hn = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * sig
        nv = H.shape[1] * 2 * sig ** 2                            # D sigma^2, sigma^2 = 2 sig^2
        meas = dict(zip(NAMES, prism_feats(Hn)))
        G0, w, M = exact_gram(a, tau, dep, v, W=W)
        assert np.allclose(G0, H @ H.conj().T, rtol=1e-8, atol=1e-8 * np.abs(G0).max()), 'identita\' G = E M E^H violata'
        pw = np.real(np.diag(M))
        L0 = predict_L0(G0, nv); L1 = predict_L1(w, pw, nv, W); L2 = predict_L2(w, pw, nv)
        offdiag = 1 - np.sum(pw ** 2) / np.sum(np.abs(M) ** 2)    # quota di energia fuori diagonale di M
        rows.append(dict(speed=speed, snr_db=L2['snr_db'], offdiag=offdiag,
                         **{f'meas_{k}': meas[k] for k in NAMES},
                         **{f'L0_{k}': L0[k] for k in L0}, **{f'L1_{k}': L1[k] for k in L1},
                         L2_delta=L2['delta'], L2_mu=L2['mu'],
                         L2s_delta=L2['delta_small'], L2s_mu=L2['mu_small']))
    return rows

def _score(rows, key_meas, key_pred):
    x = np.array([r[key_meas] for r in rows]); y = np.array([r[key_pred] for r in rows])
    return float(np.corrcoef(x, y)[0, 1]), float(np.median(np.abs(x - y) / (np.abs(x) + 1e-9)))

def table_coefficients(rows):
    out = {}
    print('\n=== P1/P2 — coefficienti misurati (codice del paper, finestra rumorosa) vs predizioni ===')
    print(f'{"coeff.":9s} {"L0: Gram esatta":>22s} {"L1: WSSUS":>22s} {"L2: forma chiusa":>22s}')
    print(f'{"":9s} {"r    err.med.":>22s} {"r    err.med.":>22s} {"r    err.med.":>22s}')
    for k in ['delta', 'mu', 'rho_eff', 'zeta', 'eta']:
        s0 = _score(rows, f'meas_{k}', f'L0_{k}'); s1 = _score(rows, f'meas_{k}', f'L1_{k}')
        s2 = _score(rows, f'meas_{k}', f'L2_{k}') if k in ('delta', 'mu') else (np.nan, np.nan)
        out[k] = dict(L0=s0, L1=s1, L2=s2)
        f = lambda s: f'{s[0]:6.3f}  {100*s[1]:6.1f}%' if np.isfinite(s[0]) else f'{"-":>15s}'
        print(f'{k:9s} {f(s0):>22s} {f(s1):>22s} {f(s2):>22s}')
    od = np.array([r['offdiag'] for r in rows])
    print(f'energia fuori diagonale della Gram delle firme M: mediana {np.median(od):.2f} '
          f'(0 = WSSUS esatto) | SNR per snapshot: mediana {np.median([r["snr_db"] for r in rows]):.1f} dB')
    out['offdiag_median'] = float(np.median(od))
    return out


# ------------------------------------------------------------------ esperimento 2: tempo-banda
def experiment_time_bandwidth(seed=1, W=32, n_rep=40, paths=60):
    """Scattering 3D isotropo ricco (spettro Doppler piatto): rho_eff vs 2 f_max T."""
    rng = np.random.default_rng(seed); out = []
    for speed in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
        vals = []
        for _ in range(n_rep):
            a, tau, dep = random_scene(rng, n_ap=4, paths=paths, k_factor_db=-20, spread=1.0)
            v = unit(rng.normal(size=3)) * speed
            H = synth_csi_window(a, tau, dep, v, W=W)
            sig = 0.03 * np.abs(H).mean()
            Hn = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * sig
            vals.append(prism_feats(Hn)[1])
        fmax = speed / (C0 / 3.5e9); T = W / 200.0
        out.append(dict(speed=speed, tb=2 * fmax * T, rho_eff=float(np.mean(vals)), sd=float(np.std(vals))))
    print('\n=== P2 — rango efficace vs prodotto tempo-banda Doppler (scattering 3D isotropo) ===')
    print('  v [m/s]   2 f_max T   rho_eff misurato')
    for r in out: print(f'   {r["speed"]:4.1f}      {r["tb"]:5.2f}      {r["rho_eff"]:5.2f} ± {r["sd"]:.2f}')
    x = np.array([r['tb'] for r in out]); y = np.array([r['rho_eff'] for r in out])
    sl, ic = np.polyfit(x, y, 1)
    print(f'  retta: rho_eff = {sl:.2f} * (2 f_max T) + {ic:.2f} | r = {np.corrcoef(x, y)[0,1]:.3f}')
    return out, dict(slope=float(sl), intercept=float(ic), r=float(np.corrcoef(x, y)[0, 1]))


# ------------------------------------------------------------------ esperimento 3: Wiener-Hopf
def experiment_wh(seed=2, W=32, d=8, n_rep=200):
    rng = np.random.default_rng(seed); res = {}
    # (a) pavimento statico: v = 0 su scenari diversi vs rumore bianco puro
    st, wn = [], []
    for _ in range(n_rep):
        a, tau, dep = random_scene(rng)
        H = synth_csi_window(a, tau, dep, np.zeros(3), W=W)
        sig = 0.03 * np.abs(H).mean()
        st.append(wh_features(H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * sig, d))
        Nw = rng.standard_normal((W, 512)) + 1j * rng.standard_normal((W, 512))
        wn.append(wh_features(Nw, d))
    st, wn = np.array(st), np.array(wn)
    res['static_floor'] = dict(names=['PE', 'rho', 'r', 'mean_abs_lambda'],
                               static_mean=st.mean(0).tolist(), static_sd=st.std(0).tolist(),
                               white_mean=wn.mean(0).tolist(), circular_law_rho=float(np.sqrt(d / (W - 1))))
    print('\n=== P3a — finestra statica: i coefficienti WH sono universali (dipendono solo da W, d) ===')
    print(f'                     PE      rho(W*)    r      mean|lambda|')
    print(f'  canale statico   ' + '  '.join(f'{m:.3f}±{s:.3f}' for m, s in zip(st.mean(0), st.std(0))))
    print(f'  rumore bianco    ' + '  '.join(f'{m:.3f}      ' for m in wn.mean(0)))
    print(f'  stima legge circolare per rho: sqrt(d/(W-1)) = {np.sqrt(d/(W-1)):.3f}')

    # (b) moto coerente: gli angoli degli autovalori di W* sono le pulsazioni Doppler
    errs = []
    for _ in range(n_rep):
        K = int(rng.integers(1, 5))                              # fino a d/2 = 4 righe Doppler
        for _try in range(100):                                  # righe separate di almeno 2pi/W
            w_true = rng.uniform(0.2, 1.2, K) * rng.choice([-1, 1], K)
            if K == 1 or np.min(np.diff(np.sort(np.abs(w_true)))) > 2 * np.pi / W: break
        D = 512
        Cs = np.linalg.qr(rng.standard_normal((D, K)) + 1j * rng.standard_normal((D, K)))[0]   # firme ortonormali
        amp = rng.uniform(0.6, 1.0, K)
        H = (np.exp(1j * np.outer(np.arange(W), w_true)) * amp) @ Cs.T
        sig = 0.03 * np.abs(H).mean()
        Hn = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * sig
        lam = np.linalg.eigvals(wiener_hopf(local_trajectory(Hn, d)))
        est = np.sort(np.abs(np.angle(lam[np.argsort(-np.abs(lam))[:2 * K]])))
        tru = np.sort(np.repeat(np.abs(w_true), 2))
        errs.append(np.max(np.abs(est - tru)))
    res['doppler_angles'] = dict(n=len(errs), median_err_rad=float(np.median(errs)),
                                 p90_err_rad=float(np.percentile(errs, 90)), resolution_rad=float(2 * np.pi / W))
    print('\n=== P3b — moto coerente: arg(autovalori di W*) = pulsazioni Doppler ===')
    print(f'  {len(errs)} finestre con 1-4 righe Doppler: errore massimo per finestra, mediana '
          f'{np.median(errs):.4f} rad, 90° percentile {np.percentile(errs, 90):.4f} rad '
          f'(risoluzione di Fourier 2pi/W = {2*np.pi/W:.3f} rad)')

    # (c) soglia in SNR: |lambda| del modo Doppler vs sovrapposizione BBP, una riga Doppler
    def bbp(g, D):
        th = W * g / 2; c = W / (2 * D)
        return float((1 - c / th ** 2) / (1 + c / th)) if th > np.sqrt(c) else 0.0
    rowsc = []
    for D in (256, 1024):
        for snr_db in [-28, -25, -22, -19, -16, -13, -10, -5, 0, 10, 30]:
            vals = []
            for _ in range(80):
                c = rng.standard_normal(D) + 1j * rng.standard_normal(D); c /= np.linalg.norm(c)
                w0 = rng.uniform(0.3, 1.2)
                H = np.exp(1j * np.arange(W) * w0)[:, None] * c[None, :]          # ||h_t||^2 = 1
                s2 = 1.0 / (D * 10 ** (snr_db / 10))                              # g = 1/(D sigma^2)
                Hn = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * np.sqrt(s2 / 2)
                lam = np.linalg.eigvals(wiener_hopf(local_trajectory(Hn, d)))
                vals.append(np.sort(np.abs(lam))[-2:].mean())
            g = 10 ** (snr_db / 10)
            rowsc.append(dict(D=D, snr_db=snr_db, measured=float(np.mean(vals)), bbp=bbp(g, D),
                              threshold_db=float(10 * np.log10(np.sqrt(2 / (W * D))))))
    res['snr_threshold'] = rowsc
    floor = float(wn[:, 1].mean())
    print('\n=== P3c — soglia in SNR del modo Doppler: |lambda| misurato vs sovrapposizione BBP ===')
    print(f'  (sotto soglia il valore misurato e\' il pavimento statico, rho ~ {floor:.2f})')
    for D in (256, 1024):
        thr = 10 * np.log10(np.sqrt(2 / (W * D)))
        print(f'  D = {D}: soglia predetta g* = sqrt(2/(W D)) = {thr:.1f} dB')
        print('    SNR [dB]   misurato   BBP')
        for r in rowsc:
            if r['D'] == D: print(f'     {r["snr_db"]:5.0f}     {r["measured"]:.3f}     {r["bbp"]:.3f}')
    return res


# ------------------------------------------------------------------ tutto
def run_all(out_dir=None, n=600):
    rows = experiment_coefficients(n=n)
    T1 = table_coefficients(rows)
    tb_rows, tb_fit = experiment_time_bandwidth()
    WH = experiment_wh()
    R = dict(coefficients=T1, time_bandwidth=dict(rows=tb_rows, fit=tb_fit), wiener_hopf=WH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        keys = list(rows[0].keys())
        with open(os.path.join(out_dir, 'theory_coefficients.csv'), 'w') as f:
            f.write(','.join(keys) + '\n')
            for r in rows: f.write(','.join(f'{r[k]:.6g}' for k in keys) + '\n')
        with open(os.path.join(out_dir, 'theory_time_bandwidth.csv'), 'w') as f:
            f.write('speed,tb,rho_eff,sd\n')
            for r in tb_rows: f.write(f'{r["speed"]},{r["tb"]:.4f},{r["rho_eff"]:.4f},{r["sd"]:.4f}\n')
        with open(os.path.join(out_dir, 'theory_snr_threshold.csv'), 'w') as f:
            f.write('D,snr_db,measured,bbp,threshold_db\n')
            for r in WH['snr_threshold']:
                f.write(f'{r["D"]},{r["snr_db"]},{r["measured"]:.4f},{r["bbp"]:.4f},{r["threshold_db"]:.2f}\n')
        json.dump(R, open(os.path.join(out_dir, 'theory_summary.json'), 'w'), indent=1)
    return R


if __name__ == '__main__':
    run_all(out_dir=os.environ.get('PRISM_THEORY_OUT'))

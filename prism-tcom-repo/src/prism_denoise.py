"""
prism_denoise.py — coefficienti PRISM compensati dal rumore.

PROBLEMA. Sul benchmark MP3D un classificatore addestrato all'SNR nativo (31 dB) scende al caso
quando l'SNR in esercizio e' sotto 5 dB. La causa e' nella nota teorica: il rumore aggiunge
D sigma^2 I alla matrice di Gram della finestra e sposta i coefficienti di una quantita' che
dipende dall'SNR.

RIMEDIO. Tutto discende dal modello a covarianza "spiked" gia' usato in P3. Posto nv = D sigma^2
e c = W/D, un modo di segnale con autovalore vero th*nv produce nella Gram osservata
    autovalore   l/nv  = (1 + th)(1 + c/th)                     (relazione BBP)
    autovettore  u^ con sovrapposizione  cos^2 = (1 - c/th^2)/(1 + c/th)  con quello vero,
purche' th > sqrt(c). Sotto questa soglia il modo non e' distinguibile dal rumore.

  1. Pavimento di rumore nv, senza conoscere il segnale:
       'tail' : gli autovalori sotto il bordo di Marchenko-Pastur nv (1 + sqrt(c))^2 sono rumore;
                nv e' la loro media (iterazione a punto fisso);
       'band' : lo spettro Doppler occupa |f| < F_s/4 (pedoni a 3.5 GHz e F_s = 200 Hz: 19 Hz
                contro 50 Hz), quindi l'energia temporale fuori banda e' solo rumore;
       sigma2 : valore noto (il ricevitore lo misura sulle sottoportanti nulle).
  2. ENERGIE (ritardo zero). Gli autovalori si correggono invertendo la relazione BBP; quelli sotto
     il bordo vanno a zero. Per P1 i coefficienti di forma sono funzioni della sola Gram: si
     costruisce la finestra virtuale Xv = U sqrt(th nv), che ha la Gram corretta, e la si passa
     AL CODICE DEL PAPER (exp_axis1.feats) senza modificarlo. Da qui rho_eff, zeta, eta.
  3. PRODOTTI A RITARDO UNO. Il rumore negli autovettori e' bianco nel tempo: lascia intatta
     l'energia del modo ma attenua di cos^2 ogni prodotto fra istanti diversi. I termini
     G[t,t+1] si ricostruiscono quindi con autovalori divisi per cos^2. Da qui delta e mu.
  4. WIENER-HOPF. Stessa correzione sulla traiettoria reale del paper (c = W/(2D)): R(0) dagli
     autovalori corretti, R(1) diviso per cos_k cos_l. Entrano i modi sopra il bordo, con
     sovrapposizione almeno CMIN e, se TAU_DB e' dato, entro TAU_DB dal modo piu' forte.
     mean|lambda| e' la somma dei moduli divisa per d: conta i modi Doppler coerenti.
  5. kappa non e' funzione della Gram: si calcola sulla finestra ricostruita con il restringimento
     ottimo dei valori singolari (Gavish-Donoho).

TAU_DB. I modi deboli si vedono solo ad alto SNR. Senza soglia relativa i coefficienti di
Wiener-Hopf usano tutta l'informazione disponibile ma dipendono ancora dall'SNR; con la soglia
(-15 dB) sono invarianti finche' l'SNR lascia visibili i modi entro la soglia, al prezzo
dell'informazione dei modi piu' deboli.

Senza rumore il procedimento e' l'identita' (verificato da selftest).
"""
import numpy as np
from exp_axis1 import feats
from wh_features import D_LAT, EPS_REL

BAND_FRAC = 0.25      # frazione di F_s oltre la quale lo spettro temporale e' considerato solo rumore
MAX_RANK_FRAC = 0.75  # il sottospazio di segnale non supera questa frazione di W
CMIN = 0.5            # sovrapposizione minima di un modo per entrare nella traiettoria di Wiener-Hopf
TAU_DB = -20.0        # soglia relativa sui modi di Wiener-Hopf [dB]; None = tutti i modi sopra il rumore


# ------------------------------------------------------------------ Gram e pavimento di rumore
def gram_eig(X):
    G = X @ X.conj().T
    lam, U = np.linalg.eigh((G + G.conj().T) / 2)
    return np.clip(lam[::-1].real, 0, None), U[:, ::-1]

def mp_edge(W, D):
    return (1 + np.sqrt(W / D)) ** 2

def noise_tail(lam, D, n_iter=20):
    """nv = D sigma^2 dagli autovalori sotto il bordo di Marchenko-Pastur (punto fisso).
    Parte dall'ipotesi che il segnale occupi al piu' meta' della finestra e allarga l'insieme
    di rumore finche' e' coerente con il proprio bordo."""
    W = len(lam); r = W // 2; edge = mp_edge(W, D)
    nv = lam[r:].mean() * D / (D - r)
    for _ in range(n_iter):
        r_new = min(int((lam > nv * edge).sum()), int(MAX_RANK_FRAC * W))
        if r_new == r: break
        r = r_new
        nv = lam[r:].mean() * D / (D - r)
    return float(nv)

def noise_band(X, frac=BAND_FRAC):
    """nv = D sigma^2 dall'energia temporale fuori dalla banda Doppler (finestra di Hann)."""
    W = len(X); tap = np.hanning(W + 2)[1:-1]
    F = np.fft.fft(X * tap[:, None], axis=0)
    out = np.abs(np.fft.fftfreq(W)) >= frac
    return float((np.abs(F[out]) ** 2).sum(1).mean() / (tap ** 2).sum())


# ------------------------------------------------------------------ coefficienti compensati
def bbp(ell, c):
    """Autovalore di segnale th e sovrapposizione cos^2 dati gli autovalori osservati ell = l/nv."""
    b = ell - 1 - c; ok = ell > (1 + np.sqrt(c)) ** 2
    th = np.where(ok, (b + np.sqrt(np.clip(b * b - 4 * c, 0, None))) / 2, 0.0)
    ts = np.maximum(th, 1e-30)
    return th, np.clip(np.where(ok, (1 - c / ts ** 2) / (1 + c / ts), 0.0), 0, 1)

def _kappa(X, lam, U, nv):
    """kappa sulla finestra ricostruita con restringimento ottimo dei valori singolari."""
    W, D = X.shape; c = W / D
    if nv <= 1e-12 * lam[0]:
        P = np.abs(X) ** 2; return float((P.max(1) / (P.sum(1) + 1e-30)).mean())
    ell = lam / nv; ok = ell > (1 + np.sqrt(c)) ** 2
    w = np.where(ok, np.sqrt(np.clip((ell - c - 1) ** 2 - 4 * c, 0, None)) / np.maximum(ell, 1e-30), 0.0)
    if not ok.any(): ok[0] = True; w[0] = 1.0
    Ur = U[:, ok]; P = np.abs((Ur * w[ok][None, :]) @ (Ur.conj().T @ X)) ** 2
    return float((P.max(1) / (P.sum(1) + 1e-30)).mean())

def _wh(X, nv, d=D_LAT, cmin=None, tau_db=None):
    """[PE, rho, r, mean|lambda|] sulla traiettoria reale del paper, con autovalori e prodotti
    a ritardo uno corretti."""
    cmin = CMIN if cmin is None else cmin
    W, D = X.shape
    Xr = np.concatenate([X.real, X.imag], 1); Xr = Xr - Xr.mean(0, keepdims=True)
    ev, U = np.linalg.eigh(Xr @ Xr.T); ev, U = np.clip(ev[::-1], 0, None)[:d], U[:, ::-1][:, :d]
    if nv > 1e-12 * ev[0]:
        th, cos2 = bbp(ev / nv, W / (2 * D)); keep = cos2 >= cmin
        if tau_db is not None: keep &= th >= th[0] * 10 ** (tau_db / 10)
        if not keep.any(): keep[0] = True; th[0] = max(th[0], 1e-9); cos2[0] = max(cos2[0], cmin)
        ev, U, cos2 = (th * nv)[keep], U[:, keep], cos2[keep]
    else:
        keep = ev > 1e-9 * ev[0]
        if tau_db is not None: keep &= ev >= ev[0] * 10 ** (tau_db / 10)
        ev, U = ev[keep], U[:, keep]; cos2 = np.ones(int(keep.sum()))
    z = U * np.sqrt(ev)[None, :]; z /= (np.linalg.norm(z, axis=1).mean() + 1e-12)
    N, k = z.shape
    R0 = z.T @ z / N; R1 = z[1:].T @ z[:-1] / (N - 1)
    R0i = np.linalg.inv(R0 + EPS_REL * np.trace(R0) / k * np.eye(k))
    Wst = R1 @ R0i                                     # predittore del paper sulla traiettoria osservata
    err = z[1:] - z[:-1] @ Wst.T
    PE = np.linalg.norm(err, axis=1).mean() / (np.linalg.norm(z, axis=1).mean() + 1e-12)
    res = (np.linalg.norm(err, axis=1) ** 2).sum() / ((np.linalg.norm(z[1:] - z[:-1], axis=1) ** 2).sum() + 1e-12)
    R1c = R1 / np.sqrt(np.outer(cos2, cos2)); Wc = R1c @ R0i   # prodotti a ritardo uno corretti
    Ra = z[:-1].T @ z[:-1] / (N - 1); Rb = z[1:].T @ z[1:] / (N - 1)
    mse = lambda Wm, Rl: np.trace(Rb - Wm @ Rl.T - Rl @ Wm.T + Wm @ Ra @ Wm.T)   # errore quadratico di Wm
    mse_o = max(mse(Wst, R1), 1e-30); mse_c = max(mse(Wc, R1c), 0.0)
    st_o = max(np.trace(Ra + Rb - R1 - R1.T), 1e-30); st_c = max(np.trace(Ra + Rb - R1c - R1c.T), 1e-30)
    lam = np.clip(np.abs(np.linalg.eigvals(Wc)), 0, 1.0)
    return np.array([PE * np.sqrt(mse_c / mse_o), lam.max(), res * (mse_c / mse_o) * (st_o / st_c), lam.sum() / d])

def compensated_taus(X, taus=(TAU_DB,), sigma2=None, method='tail', d=D_LAT, cmin=None):
    """Coefficienti compensati per piu' soglie relative in una sola passata.
    Ritorna (array (len(taus), 10), info). I primi sei coefficienti non dipendono dalla soglia."""
    cmin = CMIN if cmin is None else cmin
    X = np.asarray(X, dtype=complex); W, D = X.shape
    lam, U = gram_eig(X)
    if sigma2 is not None: nv = D * float(sigma2)
    elif method == 'tail': nv = noise_tail(lam, D)
    elif method == 'band': nv = noise_band(X)
    else: raise ValueError(method)
    if nv > 1e-12 * lam[0]:
        th, cos2 = bbp(lam / nv, W / D); r = max(int((th > 0).sum()), 1)
        ls = th[:r] * nv; ls[0] = max(ls[0], 1e-12 * lam[0]); c2 = np.clip(cos2[:r], cmin, 1.0)
    else:
        r = max(int((lam > 1e-12 * lam[0]).sum()), 1); ls = lam[:r].copy(); c2 = np.ones(r)
    Ur = U[:, :r]
    f6 = feats(Ur * np.sqrt(ls)[None, :])              # finestra virtuale: rho_eff, zeta, eta
    Gd = (Ur * ls[None, :]) @ Ur.conj().T               # energie
    Go = (Ur * (ls / c2)[None, :]) @ Ur.conj().T        # prodotti a ritardo uno
    d0 = np.clip(np.real(np.diag(Gd)), 1e-30, None); off = np.diag(Go, 1)
    f6[3] = 1 - np.mean(np.clip(np.abs(off) / np.sqrt(d0[:-1] * d0[1:]), 0, 1))
    f6[4] = np.mean(np.sqrt(np.clip(d0[:-1] + d0[1:] - 2 * off.real, 0, None))) / np.mean(np.sqrt(d0))
    f6[0] = _kappa(X, lam, U, nv)
    out = np.stack([np.concatenate([f6, _wh(X, nv, d, cmin, t)]) for t in taus])
    ps = max(np.mean(np.abs(X) ** 2) - nv / D, 1e-300)
    return out, dict(rank=r, sigma2=nv / D, snr_db=10 * np.log10(ps / max(nv / D, 1e-300)))

def compensated(X, sigma2=None, method='tail', d=D_LAT, tau_db=TAU_DB, cmin=None, return_info=False):
    """Dieci coefficienti PRISM compensati dal rumore, nello stesso ordine del paper:
    [kappa, rho_eff, zeta, delta, mu, eta, PE, rho, r, mean|lambda|].
    sigma2: varianza di rumore per elemento se nota; altrimenti stimata con `method`.
    tau_db: soglia relativa sui modi di Wiener-Hopf (None = tutti i modi sopra il rumore)."""
    out, info = compensated_taus(X, (tau_db,), sigma2, method, d, cmin)
    return (out[0], info) if return_info else out[0]


# ------------------------------------------------------------------ collaudo
def selftest(seed=0):
    """(1) senza rumore la compensazione e' l'identita'; (2) le stime del rumore sono corrette;
    (3) i coefficienti compensati dipendono dall'SNR molto meno di quelli del paper."""
    from sionna_semantic import synth_csi_window, mock_paths, zone_velocity
    from wh_features import wh_features
    rng = np.random.default_rng(seed); worst = 0.0; est = {'tail': [], 'band': []}
    for k in range(40):
        zt = ['corridor', 'open', 'room', 'stairs'][k % 4]
        a, tau, dep = mock_paths(zt, seed=int(rng.integers(1 << 30)))
        v = zone_velocity(zt, np.array([1., 0, 0]), rng)
        X0 = synth_csi_window(a, tau, dep, v, Fs=200.0)
        ref = np.concatenate([feats(X0), wh_features(X0)])
        got = compensated(X0, sigma2=0.0, tau_db=None)
        # i primi sei coincidono sempre; i quattro di Wiener-Hopf quando la finestra ha almeno d modi reali
        # (sotto d modi il codice del paper regolarizza modi nulli, qui vengono esclusi)
        Xr = np.concatenate([X0.real, X0.imag], 1); Xr = Xr - Xr.mean(0)
        sv = np.linalg.svd(Xr, compute_uv=False); full = (sv[:D_LAT] ** 2 > 1e-9 * sv[0] ** 2).all()
        cmp = list(range(10)) if full else list(range(6))
        worst = max(worst, np.max(np.abs(got[cmp] - ref[cmp]) / (np.abs(ref[cmp]) + 1e-3)))
        s2 = np.mean(np.abs(X0) ** 2) / 10 ** (rng.uniform(-10, 30) / 10)
        X = X0 + (rng.standard_normal(X0.shape) + 1j * rng.standard_normal(X0.shape)) * np.sqrt(s2 / 2)
        lam, _ = gram_eig(X)
        est['tail'].append(noise_tail(lam, X.shape[1]) / X.shape[1] / s2)
        est['band'].append(noise_band(X) / X.shape[1] / s2)
    assert worst < 1e-3, f'compensazione non neutra senza rumore: scarto relativo {worst:.2e}'
    for m, e in est.items():
        e = np.array(e)
        assert 0.85 < np.median(e) < 1.15 and e.min() > 0.6 and e.max() < 1.6, (m, np.median(e), e.min(), e.max())
        print(f'  stima del rumore [{m}]: sigma2_stimata/sigma2_vera mediana {np.median(e):.3f}, intervallo [{e.min():.2f}, {e.max():.2f}]')
    print(f'  senza rumore: scarto relativo massimo dai coefficienti del paper {worst:.1e}')
    # (3) canary: fra 30 dB e 0 dB i coefficienti compensati si spostano molto meno di quelli del paper
    F = {k: [] for k in ('o30', 'o0', 'c30', 'c0')}
    for k in range(120):
        zt = ['corridor', 'open', 'room', 'stairs'][k % 4]
        a, tau, dep = mock_paths(zt, seed=int(rng.integers(1 << 30)))
        X0 = synth_csi_window(a, tau, dep, zone_velocity(zt, np.array([1., 0, 0]), rng), Fs=200.0)
        ps = np.mean(np.abs(X0) ** 2)
        for tag, snr in (('30', 30.0), ('0', 0.0)):
            X = X0 + (rng.standard_normal(X0.shape) + 1j * rng.standard_normal(X0.shape)) * np.sqrt(ps / 10 ** (snr / 10) / 2)
            F['o' + tag].append(np.concatenate([feats(X), wh_features(X)])); F['c' + tag].append(compensated(X))
    F = {k: np.array(v) for k, v in F.items()}
    dr_o = np.median(np.abs(F['o0'] - F['o30']) / F['o30'].std(0), 0)
    dr_c = np.median(np.abs(F['c0'] - F['c30']) / F['c30'].std(0), 0)
    names = ['kappa', 'rho_eff', 'zeta', 'delta', 'mu', 'eta', 'PE', 'rho', 'r', '|lam|']
    print('  spostamento mediano fra 30 dB e 0 dB, in deviazioni standard (paper -> compensato):')
    print('   ' + '  '.join(f'{n} {a:.2f}->{b:.2f}' for n, a, b in zip(names, dr_o, dr_c)))
    for j in (1, 3, 4, 6):                              # rho_eff, delta, mu, PE
        assert dr_c[j] < 0.25 * dr_o[j], f'{names[j]}: la compensazione non riduce lo spostamento ({dr_o[j]:.2f} -> {dr_c[j]:.2f})'
    print('[OK] prism_denoise')

if __name__ == '__main__':
    selftest()

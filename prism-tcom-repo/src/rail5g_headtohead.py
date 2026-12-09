"""
rail5g_headtohead.py — PRISM contro gli stimatori di velocita' esistenti, sugli stessi dati.

Dati: RAIL-5G (Fraunhofer IIS, CC BY-SA 4.0): 5G NR banda n77, portante 3.95 GHz, SRS da 100 MHz a 100 Hz,
8 unita' radio, terminale mobile con posizione di riferimento. Stesse finestre e stessa divisione di
rail5g_speed.py (una registrazione esclusa a turno). Canary: le velocita' vere coincidono con quella cache.

METODI
  PRISM phi+      dieci coefficienti del paper (non modificati), regressione ridge.
  WiSpeed         Zhang, Chen, Wang, Liu, IEEE IoT J. 2018: autocorrelazione temporale della POTENZA del CFR
                  (|H(t,f)|^2, media tolta), mediata su sottoportanti e unita' radio; per un terminale mobile in
                  ambiente ricco di cammini vale J0^2(k v tau). La velocita' e' v = 3.8317 / (k tau*), con tau* il
                  primo massimo locale dopo il primo minimo (interpolazione parabolica). Nessun addestramento.
  Covarianza      stimatore classico (rassegna di Tepedelenlioglu et al., 2001): coefficiente di correlazione
                  complesso del canale ai ritardi k = 1..4, r(k) = media_t |<h_t, h_t+k>| / sqrt(P_t P_t+k),
                  con le potenze corrette del rumore (pavimento stimato dagli autovalori di coda della Gram);
                  il modulo per istante rende lo stimatore insensibile alla fase comune casuale. La velocita' e'
                  quella che minimizza sum_k (r(k) - |J0(k v 2 pi Ts / lambda)|)^2. Nessun addestramento.
  ... calibrato   stessa uscita, piu' una retta stimata sulle registrazioni di addestramento.
  ACF appresa     riferimento appreso di pari dimensione: |r(k)| complesso e ACF di potenza ai ritardi 1..5
                  (10 numeri), regressione ridge. Se uguaglia PRISM, i coefficienti specifici non aggiungono nulla.

METRICHE (una registrazione esclusa a turno; sulle finestre di quella registrazione)
  errore assoluto medio [m/s], R^2, Spearman, MAPE sopra 0.3 m/s (la metrica di WiSpeed),
  e intervallo al 95% della differenza di errore rispetto a PRISM (bootstrap appaiato per blocchi di finestre).

USO: python3 -I rail5g_headtohead.py /cartella/take /cartella/cache
"""
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.special import j0

FC = 3.95e9; LAM = 299792458.0 / FC; K_WAVE = 2 * np.pi / LAM; TS = 0.01
X_PEAK = 3.8317                      # primo massimo di J0^2 dopo lo zero (zero di J1)
V_GRID = np.linspace(0, 2.0, 2001)
N_RU, N_TAP = 8, 96


# ------------------------------------------------------------------ stimatori
def wispeed(h, max_lag=None):
    """h (W, 8*96) complesso, CIR. -> (velocita' [m/s] o nan, ACF di potenza ai ritardi 0..L)."""
    W = len(h); L = max_lag or W // 2
    H = np.fft.fft(h.reshape(W, N_RU, N_TAP), axis=2).reshape(W, -1)
    G = np.abs(H) ** 2; G = G / G.mean(0, keepdims=True); G = G - G.mean(0, keepdims=True)
    var = (G ** 2).mean(0) + 1e-30
    acf = np.array([((G[:W - k] * G[k:]).mean(0) / var).mean() for k in range(L + 1)])
    v = np.nan
    d = np.diff(acf)
    mins = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0)) + 1           # primo minimo locale
    if len(mins):
        after = np.flatnonzero((d[mins[0]:-1] > 0) & (d[mins[0] + 1:] <= 0)) + mins[0] + 1
        if len(after):
            i = after[0]; a, b, c = acf[i - 1], acf[i], acf[i + 1]
            den = a - 2 * b + c; t = i + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
            v = X_PEAK / (K_WAVE * t * TS)
    return v, acf

def covariance(h, nv_per_elem, K=4):
    """-> (velocita' [m/s], r(1..K)). nv_per_elem: varianza di rumore per elemento."""
    W, D = h.shape; P = (np.abs(h) ** 2).sum(1) - D * nv_per_elem; P = np.clip(P, 1e-3 * P.max(), None)
    r = np.array([np.mean(np.abs(np.sum(h[:W - k].conj() * h[k:], 1)) / np.sqrt(P[:W - k] * P[k:])) for k in range(1, K + 1)])
    r = np.clip(r, 0, 1.2)
    x = np.outer(V_GRID, np.arange(1, K + 1)) * K_WAVE * TS
    err = ((np.abs(j0(x)) - r[None, :]) ** 2).sum(1)                   # r(k) e' un modulo: si confronta con |J0|
    return float(V_GRID[np.argmin(err)]), r


# ------------------------------------------------------------------ dati
def compute(root, cache_dir, W=32, verbose=True):
    cache = os.path.join(cache_dir, f'rail5g_h2h_W{W}.npz')
    if os.path.exists(cache):
        d = np.load(cache); return {k: d[k] for k in d.files}
    import h5py
    from exp_axis1 import feats
    from wh_features import wh_features
    from prism_denoise import gram_eig, noise_tail
    from rail5g_speed import phase_align
    rows = {}
    for p in sorted(glob.glob(os.path.join(root, 'take*.h5'))):
        take = int(os.path.basename(p)[4:-3]); ds = h5py.File(p, 'r')['ds']
        out = {k: [] for k in ('F', 'speed', 'v_wi', 'v_cov', 'acf', 'rk', 'take', 'start')}
        for s in range(0, len(ds) - W + 1, W):
            r = ds[s:s + W]
            if not r['antenna_mask'].all(): continue
            h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1]).reshape(W, -1).astype(complex)
            t = r['timestamp'].astype(float); ref = r['reference'].astype(float)
            if not np.isfinite(h).all() or np.abs(h).max() == 0 or np.max(np.diff(t)) > 0.015: continue
            if r['interpolation_diff'].max() >= 1.0 or not np.isfinite(ref).all(): continue
            X = phase_align(h)
            out['F'].append(np.concatenate([feats(X), wh_features(X)]))
            out['speed'].append(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum() / (t[-1] - t[0]))
            v1, acf = wispeed(h); out['v_wi'].append(v1); out['acf'].append(acf[1:6])
            lam, _ = gram_eig(h); nv = noise_tail(lam, h.shape[1]) / h.shape[1]
            v2, rk = covariance(h, nv); out['v_cov'].append(v2); out['rk'].append(rk)
            out['take'].append(take); out['start'].append(s)
        for k, v in out.items(): rows.setdefault(k, []).append(np.array(v))
        if verbose: print(f'  take {take}: {len(out["speed"])} finestre (W={W})', flush=True)
    S = {k: np.concatenate(v) for k, v in rows.items()}
    os.makedirs(cache_dir, exist_ok=True); np.savez_compressed(cache, **S)
    return S


# ------------------------------------------------------------------ valutazione
def _ridge():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

def predictions(S):
    """Predizioni con una registrazione esclusa a turno. I metodi senza addestramento usano la loro uscita;
    un'uscita mancante (nessun picco trovato) diventa la mediana delle uscite valide di addestramento."""
    y, tk = S['speed'], S['take']; P = {}
    learned = {'PRISM phi+ (10)': S['F'], 'PRISM delta, mu': S['F'][:, [3, 4]],
               'ACF appresa (10 ritardi)': np.concatenate([S['rk'][:, :5] if S['rk'].shape[1] >= 5 else np.pad(S['rk'], ((0, 0), (0, 5 - S['rk'].shape[1]))), S['acf']], 1)}
    for name, X in learned.items():
        p = np.zeros_like(y)
        for t in np.unique(tk): p[tk == t] = _ridge().fit(X[tk != t], y[tk != t]).predict(X[tk == t])
        P[name] = p
    for name, v in (('ACF potenza, primo massimo (J0^2)', S['v_wi']), ('Covarianza', S['v_cov'])):
        raw = np.where(np.isfinite(v), v, np.nan); pf = np.zeros_like(y); pc = np.zeros_like(y)
        for t in np.unique(tk):
            tr, te = tk != t, tk == t
            fill = np.nanmedian(raw[tr]); x = np.where(np.isfinite(raw), raw, fill)
            pf[te] = x[te]
            ok = tr & np.isfinite(raw); a, b = np.polyfit(raw[ok], y[ok], 1); pc[te] = a * x[te] + b
        P[f'{name} (senza addestramento)'] = pf; P[f'{name} (calibrato)'] = pc
    return P

def _metrics(p, y):
    from scipy.stats import spearmanr
    m = y > 0.3
    return dict(mae=float(np.mean(np.abs(p - y))), r2=float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                spearman=float(spearmanr(p, y).correlation), mape=float(np.mean(np.abs(p[m] - y[m]) / y[m]) * 100))

def report(S, label='', n_boot=2000, block=10, seed=0):
    y, tk = S['speed'], S['take']; P = predictions(S); ref = 'PRISM phi+ (10)'
    print(f'\n===== Q. Confronto diretto sulla velocita\'{label} | {len(y)} finestre, una registrazione esclusa a turno =====')
    print(f'velocita\' vera: media {y.mean():.2f} m/s | WiSpeed senza picco: {np.mean(~np.isfinite(S["v_wi"])):.1%} delle finestre')
    print(f'{"metodo":<34}{"MAE m/s":>9}{"R^2":>7}{"Spearman":>10}{"MAPE >0.3":>11}   differenza di MAE da PRISM [IC 95%]')
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); nb = int(np.ceil(len(y) / block))
    blocks = [idx[i * block:(i + 1) * block] for i in range(nb)]
    boots = [np.concatenate([blocks[j] for j in rng.integers(0, nb, nb)]) for _ in range(n_boot)]
    rows = []
    for name, p in P.items():
        m = _metrics(p, y); e = np.abs(p - y) - np.abs(P[ref] - y)
        ci = np.percentile([e[b].mean() for b in boots], [2.5, 97.5]) if name != ref else (0, 0)
        m.update(method=name, d_mae=float(e.mean()), d_lo=float(ci[0]), d_hi=float(ci[1])); rows.append(m)
        tail = '' if name == ref else f'{e.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]'
        print(f'{name:<34}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%   {tail}', flush=True)
    print('Differenza positiva = errore maggiore di PRISM. Bootstrap appaiato per blocchi di', block, 'finestre consecutive.')
    print(f'\n{"fascia [m/s]":<14}{"finestre":>9}' + ''.join(f'{n[:16]:>18}' for n in P))
    for a, b in ((0, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.3)):
        mk = (y >= a) & (y < b)
        if mk.sum(): print(f'{f"{a:.1f}-{b:.1f}":<14}{int(mk.sum()):>9}' + ''.join(f'{np.mean(np.abs(p[mk] - y[mk])):18.3f}' for p in P.values()))
    print('(errore assoluto medio per fascia di velocita\' vera)')
    return rows, P

def selftest():
    """Su canali sintetici con spettro di Clarke i due stimatori senza addestramento devono trovare la velocita'."""
    rng = np.random.default_rng(0); W, D, Np = 128, N_RU * N_TAP, 200
    for v in (0.5, 1.0, 1.5):
        fd = v / LAM; th = rng.uniform(0, 2 * np.pi, Np); g = (rng.standard_normal((Np, D)) + 1j * rng.standard_normal((Np, D))) / np.sqrt(2 * Np)
        h = np.exp(2j * np.pi * fd * np.cos(th)[None, :] * np.arange(W)[:, None] * TS) @ g
        h = h + 0.05 * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(2)
        vw, _ = wispeed(h); vc, _ = covariance(h, 0.05 ** 2)
        print(f'  v vera {v:.1f} m/s -> WiSpeed {vw:.2f}, covarianza {vc:.2f}')
        assert abs(vw - v) < 0.15 * v and abs(vc - v) < 0.15 * v
    print('[OK] stimatori di riferimento')


# ------------------------------------------------------------------ contesto lungo per i metodi di riferimento
def context_baselines(root, cache_dir, S, C=128, min_ru=4, verbose=True):
    """Per ciascuna delle STESSE finestre di valutazione, WiSpeed e covarianza calcolati su C campioni centrati
    sulla finestra, con le unita' radio valide in tutto il contesto (almeno min_ru). Vantaggio dichiarato ai
    metodi di riferimento: WiSpeed e' progettato per finestre lunghe; PRISM resta a 0.32 s."""
    cache = os.path.join(cache_dir, f'rail5g_h2h_ctx{C}.npz')
    if os.path.exists(cache):
        d = np.load(cache); return {k: d[k] for k in d.files}
    import h5py
    from prism_denoise import gram_eig, noise_tail
    W = 32; out = dict(v_wi=np.full(len(S['speed']), np.nan), v_cov=np.full(len(S['speed']), np.nan), n_ru=np.zeros(len(S['speed'])))
    for take in np.unique(S['take']):
        ds = h5py.File(os.path.join(root, f'take{take}.h5'), 'r')['ds']; n = len(ds)
        for j in np.flatnonzero(S['take'] == take):
            a = int(S['start'][j]) + W // 2 - C // 2; a = min(max(a, 0), n - C)
            r = ds[a:a + C]; t = r['timestamp'].astype(float)
            if np.max(np.diff(t)) > 0.015: continue
            ru = r['antenna_mask'].all(0)
            if ru.sum() < min_ru: continue
            h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1])[:, ru].reshape(C, -1).astype(complex)
            if not np.isfinite(h).all(): continue
            global N_RU
            keep = N_RU; N_RU = int(ru.sum())
            try:
                out['v_wi'][j], _ = wispeed(h, max_lag=C // 2)
                lam, _ = gram_eig(h); nv = noise_tail(lam, h.shape[1]) / h.shape[1]
                out['v_cov'][j], _ = covariance(h, nv)
            finally:
                N_RU = keep
            out['n_ru'][j] = ru.sum()
        if verbose: print(f'  take {take}: contesto {C} campioni calcolato', flush=True)
    np.savez_compressed(cache, **out)
    return out

def report_context(S, Cx, C):
    y, tk = S['speed'], S['take']; ok = np.isfinite(Cx['v_wi']) | np.isfinite(Cx['v_cov'])
    P0 = predictions(S); ref = P0['PRISM phi+ (10)']
    print(f'\n===== Q2. Metodi di riferimento con contesto di {C} campioni ({C/100:.2f} s), PRISM a 0.32 s | stesse finestre =====')
    print(f'contesto disponibile per {ok.sum()} finestre su {len(y)}; unita\' radio usate: mediana {np.median(Cx["n_ru"][ok]):.0f}')
    print(f'{"metodo":<34}{"MAE m/s":>9}{"R^2":>7}{"Spearman":>10}{"MAPE >0.3":>11}')
    m = _metrics(ref[ok], y[ok]); print(f'{"PRISM phi+ (10), 0.32 s":<34}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%')
    m = _metrics(P0['ACF appresa (10 ritardi)'][ok], y[ok]); print(f'{"ACF appresa, 0.32 s":<34}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%')
    for name, v in (('ACF potenza, primo massimo (J0^2)', Cx['v_wi']), ('Covarianza', Cx['v_cov'])):
        raw = v.copy(); pf = np.full_like(y, np.nan); pc = np.full_like(y, np.nan)
        for t in np.unique(tk):
            tr, te = (tk != t) & ok, (tk == t) & ok
            fill = np.nanmedian(raw[tr]); x = np.where(np.isfinite(raw), raw, fill)
            pf[te] = x[te]; g = tr & np.isfinite(raw); a, b = np.polyfit(raw[g], y[g], 1); pc[te] = a * x[te] + b
        for lab, p in ((' (senza addestr.)', pf), (' (calibrato)', pc)):
            m = _metrics(p[ok], y[ok]); print(f'{name + lab + f", {C/100:.2f} s":<34}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%')
        print(f'   {name}: nessuna stima in {np.mean(~np.isfinite(raw[ok])):.1%} delle finestre')


if __name__ == '__main__':
    root, cache = sys.argv[1], sys.argv[2]
    selftest()
    d = np.load(os.path.join(cache, 'rail5g_speed_W32_common.npz'))
    S = compute(root, cache, W=32)
    assert len(S['speed']) == len(d['speed']) and np.allclose(S['speed'], d['speed']) and np.allclose(S['F'], d['F'], rtol=1e-4, atol=1e-6), 'finestre diverse da rail5g_speed'
    print('[canary] stesse finestre, stesse velocita\' e stessi coefficienti di rail5g_speed.py')
    rows, _ = report(S, ' | W = 32 (0.32 s)')
    report(compute(root, cache, W=64), ' | W = 64 (0.64 s), poche finestre: solo indicativo')
    for C in (64, 128):
        report_context(S, context_baselines(root, cache, S, C=C), C)
    snr_portability(root, cache, S)
    selftest_paper()
    report_paper(S, paper_baseline(root, cache, S))


# ------------------------------------------------------------------ trasferibilita' fra SNR
def snr_portability(root, cache_dir, S, snrs=(10, 5, 0, -5), seed=0):
    """Addestramento all'SNR nativo, prova con rumore aggiunto. PRISM originale, PRISM compensato
    (prism_denoise, soglia -20 dB) e ACF appresa (10 ritardi), sulle stesse finestre e stessa divisione.
    SNR inteso come potenza media del canale / potenza del rumore aggiunto per elemento."""
    cache = os.path.join(cache_dir, 'rail5g_h2h_snr.npz')
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True); F = d['F'].item()
    else:
        import h5py
        from exp_axis1 import feats
        from wh_features import wh_features
        from prism_denoise import compensated, gram_eig, noise_tail
        from rail5g_speed import phase_align
        conds = ['native'] + [f'snr_{s}' for s in snrs]
        F = {(k, c): [] for k in ('orig', 'comp', 'acf') for c in conds}
        for j in range(len(S['speed'])):
            ds = h5py.File(os.path.join(root, f'take{S["take"][j]}.h5'), 'r')['ds']; s0 = int(S['start'][j])
            r = ds[s0:s0 + 32]; h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1]).reshape(32, -1).astype(complex)
            ps = np.mean(np.abs(h) ** 2); rng = np.random.default_rng([seed, j])
            for c in conds:
                x = h if c == 'native' else h + (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) * np.sqrt(ps / 10 ** (float(c[4:]) / 10) / 2)
                X = phase_align(x)
                F[('orig', c)].append(np.concatenate([feats(X), wh_features(X)]))
                F[('comp', c)].append(compensated(X))
                _, acf = wispeed(x, max_lag=5); lam, _ = gram_eig(x); nv = noise_tail(lam, x.shape[1]) / x.shape[1]
                _, rk = covariance(x, nv, K=5); F[('acf', c)].append(np.concatenate([rk, acf[1:6]]))
        F = {k: np.array(v) for k, v in F.items()}
        np.savez_compressed(cache, F=np.array(F, dtype=object))
    y, tk = S['speed'], S['take']; conds = sorted({c for _, c in F}, key=lambda c: (c != 'native', -float(c[4:]) if c != 'native' else 0))
    print('\n===== Q3. Trasferibilita\' fra SNR: addestramento all\'SNR nativo, prova con rumore aggiunto | MAE [m/s] =====')
    print(f'{"SNR di prova":<14}' + ''.join(f'{n:>22}' for n in ('PRISM originale', 'PRISM compensato', 'ACF appresa (10)')) + f'{"  ACF riaddestrata":>20}')
    out = {}
    for c in conds:
        line = f'{c:<14}'
        for k in ('orig', 'comp', 'acf'):
            p = np.zeros_like(y)
            for t in np.unique(tk): p[tk == t] = _ridge().fit(F[(k, 'native')][tk != t], y[tk != t]).predict(F[(k, c)][tk == t])
            out[(k, c)] = float(np.mean(np.abs(p - y))); line += f'{out[(k, c)]:22.3f}'
        p = np.zeros_like(y)
        for t in np.unique(tk): p[tk == t] = _ridge().fit(F[('acf', c)][tk != t], y[tk != t]).predict(F[('acf', c)][tk == t])
        line += f'{np.mean(np.abs(p - y)):20.3f}'; print(line, flush=True)
    print(f'errore predicendo la media: {np.mean([np.mean(np.abs(y[tk == t] - y[tk != t].mean())) for t in np.unique(tk)]):.3f} m/s')
    return out


# ------------------------------------------------------------------ WiSpeed come nel paper (Zhang et al., IEEE IoT J. 2018)
D_PEAK = 0.54          # [lunghezze d'onda] distanza del primo picco di d/dd rho_Eix^2(d) dall'origine (eq. 12 del paper)

def _acf_power(h, n_ru, max_lag):
    """rho_G(tau): ACF della potenza del CFR, per sottoportante, poi media sulle sottoportanti (eq. 16 del paper)."""
    W = len(h)
    H = np.fft.fft(h.reshape(W, n_ru, -1), axis=2).reshape(W, -1)
    G = np.abs(H) ** 2; G = G - G.mean(0, keepdims=True)
    var = (G ** 2).mean(0) + 1e-30
    return np.array([((G[:W - k] * G[k:]).mean(0) / var).mean() for k in range(max_lag + 1)])

def _first_peak_local_regression(y, L=2, q=0.75):
    """Primo picco locale di y con il metodo del paper: finestra 2L+1, regressione lineare e quadratica,
    alpha = (SSE_lin - SSE_quad) / (SSE_quad / (2L+1-3)) ~ F(1, 2(L-1)); si accetta il centro n se alpha > eta,
    alpha[n] >= alpha dei vicini, la parabola e' concava e il vertice cade nella finestra. Ritorna la posizione
    del vertice (in campioni) o nan."""
    from scipy.stats import f as fdist
    eta = fdist.ppf(q, 1, 2 * (L - 1)); n = len(y); t = np.arange(-L, L + 1, dtype=float)
    alpha = np.full(n, -np.inf); vert = np.full(n, np.nan)
    for c in range(L, n - L):
        seg = y[c - L:c + L + 1]
        p1 = np.polyfit(t, seg, 1); p2 = np.polyfit(t, seg, 2)
        sse1 = np.sum((np.polyval(p1, t) - seg) ** 2); sse2 = np.sum((np.polyval(p2, t) - seg) ** 2)
        alpha[c] = (sse1 - sse2) / (sse2 / (2 * L + 1 - 3) + 1e-30)
        if p2[0] < 0:
            v = -p2[1] / (2 * p2[0])
            if abs(v) <= L: vert[c] = c + v
    for c in range(L, n - L):
        if alpha[c] > eta and np.isfinite(vert[c]) and alpha[c] >= alpha[max(0, c - L):c + L + 1].max():
            return float(vert[c])
    return np.nan

def wispeed_paper(h, n_ru=N_RU, sub=40, hop=5, max_lag=20, L=2):
    """Velocita' [m/s] come in WiSpeed: per ogni sotto-finestra di `sub` campioni (passo `hop`) si calcola
    rho_G, la sua derivata, il primo picco della derivata tau^, v = 0.54 lambda / tau^; poi la mediana.
    Con una sola sotto-finestra (len(h) <= sub) la mediana e' la stima stessa."""
    W = len(h); starts = range(0, max(W - sub, 0) + 1, hop) if W > sub else [0]
    est = []
    for s in starts:
        seg = h[s:s + sub] if W > sub else h
        ml = min(max_lag, len(seg) // 2)
        d = np.gradient(_acf_power(seg, n_ru, ml))
        tau = _first_peak_local_regression(d, L=L)
        if np.isfinite(tau) and tau > 0: est.append(D_PEAK * LAM / (tau * TS))
    return (float(np.median(est)) if est else np.nan), len(est)

def selftest_paper():
    """Canale sintetico con direzioni d'arrivo uniformi sulla sfera (scattering 3D isotropo), 100 Hz.
    Per un canale scalare il primo picco della derivata di sinc^2 e' a 0.59 lambda (non 0.54, che vale per il
    campo con polarizzazione dell'eq. 12): ci si attende quindi una sottostima di circa l'8%."""
    rng = np.random.default_rng(1); W, Np, D = 128, 300, N_RU * N_TAP
    for v in (0.3, 0.5, 1.0, 1.5):
        u = rng.standard_normal((Np, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        g = (rng.standard_normal((Np, D)) + 1j * rng.standard_normal((Np, D))) / np.sqrt(2 * Np)
        h = np.exp(2j * np.pi * (v / LAM) * u[:, 0][None, :] * np.arange(W)[:, None] * TS) @ g
        h = h + 0.05 * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(2)
        est, n = wispeed_paper(h)
        print(f'  v vera {v:.1f} m/s -> WiSpeed (paper) {est:.2f} m/s su {n} sotto-finestre (atteso circa {v * 0.54 / 0.59:.2f})')
        if v <= 0.5: assert abs(est - v * 0.54 / 0.59) < 0.15 * v
    print('  nota: a 100 Hz il picco cade a 3-4 campioni dall\'origine sopra 1 m/s e la stima si sposta verso il basso;')
    print('  il paper lavora a 1500 Hz. L = 2 e q = 0.75 sono la scelta piu\' favorevole trovata sui canali sintetici.')
    print('[OK] WiSpeed come nel paper')

def paper_baseline(root, cache_dir, S, C=128, min_ru=4, verbose=True):
    """WiSpeed come nel paper sulle STESSE finestre: (a) sulla sola finestra di 0.32 s; (b) con contesto di C
    campioni centrato sulla finestra e unita' radio valide in tutto il contesto."""
    cache = os.path.join(cache_dir, f'rail5g_h2h_wispeed_paper_C{C}.npz')
    if os.path.exists(cache):
        d = np.load(cache); return {k: d[k] for k in d.files}
    import h5py
    out = dict(v32=np.full(len(S['speed']), np.nan), vctx=np.full(len(S['speed']), np.nan))
    for take in np.unique(S['take']):
        ds = h5py.File(os.path.join(root, f'take{take}.h5'), 'r')['ds']; n = len(ds)
        for j in np.flatnonzero(S['take'] == take):
            s0 = int(S['start'][j]); r = ds[s0:s0 + 32]
            h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1]).reshape(32, -1).astype(complex)
            out['v32'][j], _ = wispeed_paper(h, n_ru=8, sub=32, max_lag=16)
            a = min(max(s0 + 16 - C // 2, 0), n - C); r = ds[a:a + C]
            if np.max(np.diff(r['timestamp'].astype(float))) > 0.015: continue
            ru = r['antenna_mask'].all(0)
            if ru.sum() < min_ru: continue
            h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1])[:, ru].reshape(C, -1).astype(complex)
            if np.isfinite(h).all(): out['vctx'][j], _ = wispeed_paper(h, n_ru=int(ru.sum()))
        if verbose: print(f'  take {take}: WiSpeed (paper) calcolato', flush=True)
    np.savez_compressed(cache, **out)
    return out

def report_paper(S, Wp, C=128):
    y, tk = S['speed'], S['take']; P0 = predictions(S)
    print(f'\n===== Q4. WiSpeed come nel paper (derivata dell\'ACF, regressione locale, v = 0.54 lambda / tau, mediana) | stesse finestre =====')
    print(f'{"metodo":<44}{"stime":>7}{"MAE m/s":>9}{"R^2":>7}{"Spearman":>10}{"MAPE >0.3":>11}')
    m = _metrics(P0['PRISM phi+ (10)'], y); print(f'{"PRISM phi+ (10), 0.32 s":<44}{len(y):>7}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%')
    for lab, v in ((' 0.32 s', Wp['v32']), (f' contesto {C/100:.2f} s', Wp['vctx'])):
        ok = np.isfinite(v); pf = np.zeros_like(y); pc = np.zeros_like(y)
        for t in np.unique(tk):
            tr, te = tk != t, tk == t
            fill = np.nanmedian(v[tr]); x = np.where(ok, v, fill); pf[te] = x[te]
            g = tr & ok; a, b = np.polyfit(v[g], y[g], 1); pc[te] = a * x[te] + b
        for kind, p in (('senza addestramento', pf), ('calibrato', pc)):
            m = _metrics(p, y)
            print(f'{"WiSpeed (paper), " + kind + "," + lab:<44}{int(ok.sum()):>7}{m["mae"]:9.3f}{m["r2"]:7.2f}{m["spearman"]:10.2f}{m["mape"]:10.1f}%')
        mm = ok & (y > 0.3); print(f'   solo finestre con stima e v > 0.3 m/s ({int(mm.sum())}): MAPE {np.mean(np.abs(v[mm] - y[mm]) / y[mm]) * 100:.1f}%, mediana stima/vera {np.median(v[mm] / y[mm]):.2f}')

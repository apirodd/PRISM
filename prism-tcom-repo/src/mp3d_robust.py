"""
mp3d_robust.py — robustezza di PRISM sul benchmark Matterport3D, SENZA nuovo ray tracing.

Lavora sui dataset gia' generati (finestre W x D, colonne ordinate per AP: 8 antenne x n_sub):
  A. SNR          : rumore aggiunto alle finestre fino all'SNR voluto (per snapshot, per finestra)
  B. AP           : sottoinsiemi di AP (i k piu' forti per finestra, oppure uno a caso)
  C. finestra     : primi W' < W snapshot
  F. fase         : coerenza di fase fra snapshot. Il benchmark assume snapshot coerenti in fase.
                    'cfo_20'  = offset di frequenza residuo costante nella finestra, U(-20,20) Hz
                    'aligned' = fase comune fra snapshot consecutivi annullata (derotazione): e' cio'
                                che resta osservabile quando la fase comune e' casuale (caso reale
                                verificato su RAIL-5G); elimina il Doppler medio, conserva lo spread
  D. moto         : matrice addestramento/test fra i modelli di moto (zone, uniform_dir, uniform)
  E. dose-risposta: frazione alpha di finestre con moto informativo sulla classe (le altre uniformi)
  G. compensazione: coefficienti compensati dal rumore (prism_denoise) contro quelli del paper,
                    sulla stessa finestra rumorosa; addestramento al nativo, alla stessa condizione,
                    oppure sull'unione delle condizioni SNR

Valutazione: sempre leave-one-building-out, stesso classificatore del paper. Per A-C:
  'matched'    = addestramento e test nella stessa condizione
  'mismatched' = addestramento nella condizione nativa del benchmark, test nella condizione degradata

SNR nativo. Il generatore aggiunge rumore con deviazione noise_rel * E|H| per componente, cioe'
varianza complessa sigma0^2 = 2 (noise_rel E|H|)^2. L'SNR per snapshot di una finestra e'
  g0 = (E|H|^2 - sigma0^2) / sigma0^2      (>= 27.4 dB per noise_rel = 0.03).
set_snr puo' solo ABBASSARE l'SNR (aggiunge rumore); le richieste sopra il nativo lasciano la finestra invariata.
"""
import os, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, recall_score

CLASSES = ['corridor', 'open', 'room', 'stairs']
REPS = {'shape (3)': [0, 1, 2], 'phi (6)': [0, 1, 2, 3, 4, 5],
        'phi_WH (7)': [0, 1, 2, 6, 7, 8, 9], 'phi+ (10)': list(range(10))}
SNRS = (20, 10, 5, 0, -5, -10, -15, -20)
AP_CONDS = ('ap_strong_1', 'ap_strong_2', 'ap_rand_1')
W_CONDS = (16, 24)
PHASE_CONDS = ('cfo_20', 'aligned')
FS = 200.0          # frequenza di snapshot del benchmark [Hz]


# ------------------------------------------------------------------ operazioni sulla finestra
def feats10(X):
    from exp_axis1 import feats
    from wh_features import wh_features
    return np.concatenate([feats(X), wh_features(X)])

def native_snr(X, noise_rel=0.03):
    """(sigma0^2, potenza di segnale, SNR in dB) della finestra rumorosa del benchmark."""
    s0 = 2 * (noise_rel * np.abs(X).mean()) ** 2
    ps = max(np.mean(np.abs(X) ** 2) - s0, 1e-30)
    return s0, ps, 10 * np.log10(ps / s0)

def set_snr(X, snr_db, rng, noise_rel=0.03):
    s0, ps, g0 = native_snr(X, noise_rel)
    extra = ps / 10 ** (snr_db / 10) - s0
    if extra <= 0: return X
    return X + (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)) * np.sqrt(extra / 2)

def phase_align(X):
    """Annulla la fase comune fra snapshot consecutivi (derotazione sequenziale)."""
    Y = np.array(X, dtype=complex)
    for t in range(1, len(Y)):
        Y[t] *= np.exp(-1j * np.angle(np.vdot(Y[t - 1], Y[t])))
    return Y

def add_cfo(X, f_hz, fs=FS):
    return X * np.exp(2j * np.pi * f_hz * np.arange(len(X)) / fs)[:, None]

def split_aps(X, ant_per_bs, n_sub):
    blk = ant_per_bs * n_sub
    assert X.shape[1] % blk == 0, (X.shape, blk)
    return X.reshape(X.shape[0], X.shape[1] // blk, blk)

def select_aps(X, idx, ant_per_bs, n_sub):
    Y = split_aps(X, ant_per_bs, n_sub)[:, np.atleast_1d(idx)]
    return Y.reshape(X.shape[0], -1)


# ------------------------------------------------------------------ feature per condizione, con cache
def conditions_list(snrs=SNRS, ap_conds=AP_CONDS, w_conds=W_CONDS, phase_conds=PHASE_CONDS):
    return ['native'] + [f'snr_{s}' for s in snrs] + list(ap_conds) + [f'W_{w}' for w in w_conds] + list(phase_conds)

def _subsample(ztype, max_per_class, rng):
    if not max_per_class: return np.arange(len(ztype))
    keep = []
    for c in np.unique(ztype):
        i = np.where(ztype == c)[0]
        keep.append(i if len(i) <= max_per_class else rng.choice(i, max_per_class, replace=False))
    return np.sort(np.concatenate(keep))

def compute_building(npz_path, cache_dir, max_per_class=400, seed=0, conds=None, noise_rel=0.03, verbose=True):
    """Feature (N,10) per ogni condizione, per un edificio. Cache: robust_<nome>.npz."""
    conds = conds or conditions_list()
    name = os.path.splitext(os.path.basename(npz_path))[0]
    cache = os.path.join(cache_dir, f'robust_{name}.npz')
    if os.path.exists(cache):
        c = np.load(cache, allow_pickle=True)
        if all(f'F_{k}' in c.files for k in conds) and int(c['max_per_class']) == int(max_per_class or 0):
            return {k: c[k] for k in c.files}
    d = np.load(npz_path, allow_pickle=True)
    ztype = np.array([str(z) for z in d['ztype']]); rng = np.random.default_rng(seed)
    idx = _subsample(ztype, max_per_class, rng)
    apb, nsub = int(d['ant_per_bs']), int(d['n_sub'])
    out = {f'F_{k}': np.zeros((len(idx), 10)) for k in conds}
    snr0 = np.zeros(len(idx)); n_ap = None
    Wn = d['windows']
    for j, i in enumerate(idx):
        X = Wn[i].astype(complex)
        n_ap = X.shape[1] // (apb * nsub)
        snr0[j] = native_snr(X, noise_rel)[2]
        pw = (np.abs(split_aps(X, apb, nsub)) ** 2).sum((0, 2)); order = np.argsort(-pw)
        for k in conds:
            if k == 'native': Y = X
            elif k.startswith('snr_'): Y = set_snr(X, float(k[4:]), rng, noise_rel)
            elif k.startswith('ap_strong_'): Y = select_aps(X, order[:min(int(k[10:]), n_ap)], apb, nsub)
            elif k.startswith('ap_rand_'): Y = select_aps(X, rng.choice(n_ap, min(int(k[8:]), n_ap), replace=False), apb, nsub)
            elif k.startswith('W_'): Y = X[:int(k[2:])]
            elif k.startswith('cfo_'): Y = add_cfo(X, rng.uniform(-float(k[4:]), float(k[4:])))
            elif k == 'aligned': Y = phase_align(X)
            else: raise ValueError(k)
            out[f'F_{k}'][j] = feats10(Y)
    bname = str(d['building'][0]) if 'building' in d.files else name
    out.update(ztype=ztype[idx], zinst=d['zinst'][idx].astype(int), building=np.array([bname] * len(idx)),
               snr0=snr0, n_ap=np.full(len(idx), n_ap), index=idx, max_per_class=int(max_per_class or 0))
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache, **out)
    if verbose:
        print(f'  {name:<16} {len(idx):5d} finestre | {n_ap} AP | SNR nativo mediano {np.median(snr0):.1f} dB', flush=True)
    return out

def stack(parts):
    keys = [k for k in parts[0] if k != 'max_per_class']
    return {k: np.concatenate([np.atleast_1d(p[k]) for p in parts]) for k in keys}


# ------------------------------------------------------------------ valutazione
def lobo(Ftr, Fte, ztype, building, cols):
    """LOBO: per ogni edificio, addestra su Ftr degli altri e testa su Fte dell'edificio."""
    classes = [c for c in CLASSES if (ztype == c).any()]
    y = np.array([classes.index(c) for c in ztype]); pred = np.empty_like(y)
    for b in np.unique(building):
        tr, te = building != b, building == b
        sc = StandardScaler().fit(Ftr[tr][:, cols])
        clf = LogisticRegression(max_iter=3000, class_weight='balanced').fit(sc.transform(Ftr[tr][:, cols]), y[tr])
        pred[te] = clf.predict(sc.transform(Fte[te][:, cols]))
    rec = recall_score(y, pred, average=None, labels=range(len(classes)))
    return float(balanced_accuracy_score(y, pred)), dict(zip(classes, map(float, rec)))

def sweep(S, conds, label, rep='phi+ (10)', all_reps=False):
    """Tabella matched / mismatched per una famiglia di condizioni."""
    rows = []
    reps = REPS if all_reps else {rep: REPS[rep]}
    print(f'\n===== {label} | LOBO, caso {1/len(np.unique(S["ztype"])):.2f} =====')
    print(f'{"condizione":<14}' + ''.join(f'{r+" match":>18}{r+" mism.":>18}' for r in reps))
    for k in conds:
        row = {'condition': k}; line = f'{k:<14}'
        for r, cols in reps.items():
            m, rm = lobo(S[f'F_{k}'], S[f'F_{k}'], S['ztype'], S['building'], cols)
            x, rx = lobo(S['F_native'], S[f'F_{k}'], S['ztype'], S['building'], cols)
            row[f'{r}|matched'] = m; row[f'{r}|mismatched'] = x
            row[f'{r}|recall_matched'] = rm
            line += f'{m:18.3f}{x:18.3f}'
        rows.append(row); print(line)
    return rows


# ------------------------------------------------------------------ G. coefficienti compensati dal rumore
SNRS_C = (20, 10, 5, 0, -5, -10)
COMP_KINDS = {'orig': None, 'comp': None, 'comp20': -20.0, 'comp15': -15.0}   # nome -> soglia relativa [dB]

def comp_conditions(snrs=SNRS_C):
    return ['native'] + [f'snr_{s}' for s in snrs] + ['aligned', 'aligned_snr_5']

def compute_building_comp(npz_path, cache_dir, max_per_class=400, seed=0, conds=None, noise_rel=0.03, verbose=True):
    """Per ogni condizione, sulla STESSA finestra rumorosa: coefficienti del paper ('orig') e compensati
    ('comp' senza soglia relativa, 'comp20' e 'comp15' con soglia a -20 e -15 dB), piu' l'SNR stimato
    alla cieca. Stesso sottocampione di compute_building. Cache incrementale: robustc_<nome>.npz."""
    from prism_denoise import compensated_taus
    conds = conds or comp_conditions()
    name = os.path.splitext(os.path.basename(npz_path))[0]
    cache = os.path.join(cache_dir, f'robustc_{name}.npz'); out = {}
    if os.path.exists(cache):
        c = np.load(cache, allow_pickle=True)
        if int(c['max_per_class']) == int(max_per_class or 0): out = {k: c[k] for k in c.files}
    todo = [k for k in conds if f'orig_{k}' not in out]
    if not todo: return out
    d = np.load(npz_path, allow_pickle=True)
    ztype = np.array([str(z) for z in d['ztype']])
    idx = _subsample(ztype, max_per_class, np.random.default_rng(seed))
    apb, nsub = int(d['ant_per_bs']), int(d['n_sub']); Wn = d['windows']
    taus = [COMP_KINDS[k] for k in COMP_KINDS if k != 'orig']
    for k in todo:
        out[f'orig_{k}'] = np.zeros((len(idx), 10))
        for kk in COMP_KINDS:
            if kk != 'orig': out[f'{kk}_{k}'] = np.zeros((len(idx), 10))
        out[f'snrtrue_{k}'] = np.zeros(len(idx)); out[f'snrest_{k}'] = np.zeros(len(idx))
    for j, i in enumerate(idx):
        X = Wn[i].astype(complex); g0 = native_snr(X, noise_rel)[2]
        for k in todo:
            rng = np.random.default_rng([seed, int(i), conds.index(k) if k in conds else 99])
            if k == 'native': Y, g = X, g0
            elif k.startswith('snr_'): Y = set_snr(X, float(k[4:]), rng, noise_rel); g = min(g0, float(k[4:]))
            elif k == 'aligned': Y, g = phase_align(X), g0
            elif k.startswith('aligned_snr_'):
                Y = phase_align(set_snr(X, float(k[12:]), rng, noise_rel)); g = min(g0, float(k[12:]))
            else: raise ValueError(k)
            out[f'orig_{k}'][j] = feats10(Y)
            C, info = compensated_taus(Y, taus)
            for kk, row in zip([q for q in COMP_KINDS if q != 'orig'], C): out[f'{kk}_{k}'][j] = row
            out[f'snrtrue_{k}'][j] = g; out[f'snrest_{k}'][j] = info['snr_db']
    bname = str(d['building'][0]) if 'building' in d.files else name
    out.update(ztype=ztype[idx], zinst=d['zinst'][idx].astype(int), building=np.array([bname] * len(idx)),
               index=idx, max_per_class=int(max_per_class or 0))
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache, **out)
    if verbose: print(f'  {name:<16} {len(idx):5d} finestre | condizioni calcolate: {len(todo)}', flush=True)
    return out

def lobo_pooled(S, kind, conds_train, conds_test, cols):
    """LOBO con addestramento sull'unione di piu' condizioni (stesse finestre, rumore diverso).
    Un solo addestramento per edificio escluso; ritorna {condizione di test: accuratezza bilanciata}."""
    ztype, building = S['ztype'], S['building']
    classes = [c for c in CLASSES if (ztype == c).any()]
    y = np.array([classes.index(c) for c in ztype]); pred = {c: np.empty_like(y) for c in conds_test}
    for b in np.unique(building):
        tr, te = building != b, building == b
        Xtr = np.concatenate([S[f'{kind}_{c}'][tr][:, cols] for c in conds_train]); ytr = np.tile(y[tr], len(conds_train))
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        for c in conds_test: pred[c][te] = clf.predict(sc.transform(S[f'{kind}_{c}'][te][:, cols]))
    return {c: float(balanced_accuracy_score(y, pred[c])) for c in conds_test}

def snr_estimate_report(S, conds):
    print('\n===== G0. Stima cieca dell\'SNR (autovalori di coda della Gram) =====')
    print(f'{"condizione":<16}{"SNR vero [dB]":>15}{"errore mediano [dB]":>22}{"errore 5-95% [dB]":>24}')
    rows = []
    for k in conds:
        e = S[f'snrest_{k}'] - S[f'snrtrue_{k}']; q = np.percentile(e, [5, 50, 95])
        rows.append(dict(condition=k, snr_true=float(np.median(S[f'snrtrue_{k}'])), err_med=float(q[1]), err_p5=float(q[0]), err_p95=float(q[2])))
        print(f'{k:<16}{np.median(S[f"snrtrue_{k}"]):15.1f}{q[1]:22.2f}{f"[{q[0]:.2f}, {q[2]:.2f}]":>24}')
    return rows

def sweep_comp(S, conds, rep='phi+ (10)', kinds=tuple(COMP_KINDS), pooled=True):
    """Per ogni condizione e per ogni insieme di coefficienti:
       m = addestramento e test nella stessa condizione
       x = addestramento al nativo, test nella condizione
       p = addestramento sull'unione di tutte le condizioni SNR, test nella condizione"""
    cols = REPS[rep]; snr_conds = [c for c in conds if c == 'native' or c.startswith('snr_')]
    print(f'\n===== G. Coefficienti compensati dal rumore | {rep}, LOBO, caso {1/len(np.unique(S["ztype"])):.2f} =====')
    print('m = stessa condizione; x = addestrato al nativo' + ('; p = addestrato su tutte le condizioni SNR' if pooled else ''))
    print(f'{"condizione":<15}' + ''.join(f'{k+" m":>10}{k+" x":>10}' + (f'{k+" p":>10}' if pooled else '') for k in kinds), flush=True)
    P = {k: lobo_pooled(S, k, snr_conds, conds, cols) for k in kinds} if pooled else {}
    rows = []
    for c in conds:
        row = {'condition': c}; line = f'{c:<15}'
        for k in kinds:
            ref = 'aligned' if c.startswith('aligned') else 'native'      # con fase allineata si addestra con fase allineata
            row[f'{k}|m'] = lobo(S[f'{k}_{c}'], S[f'{k}_{c}'], S['ztype'], S['building'], cols)[0]
            row[f'{k}|x'] = lobo(S[f'{k}_{ref}'], S[f'{k}_{c}'], S['ztype'], S['building'], cols)[0]
            line += f'{row[f"{k}|m"]:10.3f}{row[f"{k}|x"]:10.3f}'
            if pooled: row[f'{k}|p'] = P[k][c]; line += f'{P[k][c]:10.3f}'
        rows.append(row); print(line, flush=True)
    return rows

def drift_report(S, conds, kinds=('orig', 'comp20')):
    """Spostamento mediano dei coefficienti rispetto al nativo, in deviazioni standard del nativo."""
    names = ['kappa', 'rho_eff', 'zeta', 'delta', 'mu', 'eta', 'PE', 'rho', 'r', '|lam|']
    out = {}
    for k in kinds:
        F0 = S[f'{k}_native']; sd = F0.std(0) + 1e-12
        print(f'\n===== G1. Spostamento dei coefficienti con l\'SNR [{k}], in deviazioni standard del nativo =====')
        print(f'{"condizione":<12}' + ''.join(f'{n:>9}' for n in names))
        for c in conds:
            if not c.startswith('snr_'): continue
            z = np.median((S[f'{k}_{c}'] - F0) / sd, 0); out[f'{k}|{c}'] = z.tolist()
            print(f'{c:<12}' + ''.join(f'{v:9.2f}' for v in z))
    return out


# ------------------------------------------------------------------ modelli di moto (D, E)
def load_motion_features(ctrl_dir, buildings, cache_dir, models=('zone', 'uniform_dir', 'uniform')):
    """Feature (N,10) dei tre dataset di controllo, allineate ancora per ancora."""
    from mp3d_eval import _features_one
    M = {}
    for m in models:
        parts = []
        for b in buildings:
            p = os.path.join(ctrl_dir, f'{b}.npz' if m == 'zone' else f'{b}_{m}.npz')
            f = _features_one(p, cache_dir)
            parts.append(dict(F=np.hstack([f['stat'], f['pdyn'], f['wh']]), ztype=f['ztype'],
                              zinst=f['zinst'], building=f['building']))
        M[m] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    ref = M[models[0]]
    for m in models[1:]:
        assert len(M[m]['ztype']) == len(ref['ztype']) and (M[m]['ztype'] == ref['ztype']).all() \
            and (M[m]['zinst'] == ref['zinst']).all() and (M[m]['building'] == ref['building']).all(), \
            f'dataset {m} non allineato a {models[0]}: stesse ancore e stesso ordine sono necessari'
    return M

def motion_matrix(M, rep='phi+ (10)'):
    models = list(M); cols = REPS[rep]; ref = M[models[0]]
    print(f'\n===== D. Modello di moto: addestramento (righe) x test (colonne) | {rep}, LOBO =====')
    print(f'{"":<14}' + ''.join(f'{m:>14}' for m in models))
    out = {}
    for a in models:
        line = f'{a:<14}'
        for b in models:
            ba, _ = lobo(M[a]['F'], M[b]['F'], ref['ztype'], ref['building'], cols)
            out[f'{a}->{b}'] = ba; line += f'{ba:14.3f}'
        print(line)
    return out

def dose_response(M, alphas=(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0), n_seeds=5, rep='phi+ (10)',
                  informative='zone', neutral='uniform'):
    """alpha = frazione di finestre il cui moto porta informazione di classe (modello 'zone');
    le altre hanno moto identico fra le classi (modello 'uniform'). Stesse ancore, stessa propagazione.
      matched  : addestramento e test alla stessa alpha
      deployed : addestramento sul benchmark (alpha=1), test ad alpha"""
    cols = REPS[rep]; Fz, Fu = M[informative]['F'], M[neutral]['F']
    zt, bd = M[informative]['ztype'], M[informative]['building']
    print(f'\n===== E. Dose-risposta: frazione alpha di finestre con moto informativo | {rep}, LOBO =====')
    print(f'{"alpha":>6} {"matched":>16} {"addestr. alpha=1":>18}')
    rows = []
    for al in alphas:
        mm, dd = [], []
        for s in range(n_seeds if 0 < al < 1 else 1):
            mask = np.random.default_rng(1000 + s).random(len(zt)) < al
            Fm = np.where(mask[:, None], Fz, Fu)
            mm.append(lobo(Fm, Fm, zt, bd, cols)[0]); dd.append(lobo(Fz, Fm, zt, bd, cols)[0])
        rows.append(dict(alpha=al, matched=float(np.mean(mm)), matched_sd=float(np.std(mm)),
                         deployed=float(np.mean(dd)), deployed_sd=float(np.std(dd))))
        print(f'{al:6.2f} {np.mean(mm):10.3f}±{np.std(mm):.3f} {np.mean(dd):12.3f}±{np.std(dd):.3f}')
    return rows


# ------------------------------------------------------------------ salvataggio (JSON + CSV per pgfplots)
def save_results(res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, 'robustness_results.json'), 'w'), indent=1, default=float)
    for fam in ('snr', 'ap', 'window', 'phase'):
        if fam in res:
            keys = [k for k in res[fam][0] if not k.endswith('recall_matched')]
            with open(os.path.join(out_dir, f'robustness_{fam}.csv'), 'w') as f:
                f.write(','.join(k.replace(' ', '').replace('|', '_') for k in keys) + '\n')
                for r in res[fam]: f.write(','.join(str(r[k]) if isinstance(r[k], str) else f'{r[k]:.4f}' for k in keys) + '\n')
    for name in [k for k in res if k.startswith('comp')]:
        keys = list(res[name][0])
        with open(os.path.join(out_dir, f'robustness_{name}.csv'), 'w') as f:
            f.write(','.join(k.replace('|', '_') for k in keys) + '\n')
            for r in res[name]: f.write(','.join(str(r[k]) if isinstance(r[k], str) else f'{r[k]:.4f}' for k in keys) + '\n')
    if 'dose' in res:
        with open(os.path.join(out_dir, 'robustness_dose.csv'), 'w') as f:
            f.write('alpha,matched,matched_sd,deployed,deployed_sd\n')
            for r in res['dose']: f.write(','.join(f'{r[k]:.4f}' for k in ('alpha', 'matched', 'matched_sd', 'deployed', 'deployed_sd')) + '\n')
    print('risultati salvati in', out_dir)

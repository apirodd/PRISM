"""
mp3d_motion.py — quanto dipende il risultato dal modello di moto assegnato?

Usa la cache COMPLETA dei cammini (mp3d_generate.generate(save_paths=True, max_anchors=None)):
ogni schema di moto si risintetizza dai cammini tracciati, senza ray tracing.

Il benchmark assegna a ogni classe un moto tipico ('zone'): corridoio veloce lungo l'asse, stanza
quasi ferma, spazio aperto a passo lento in direzione casuale, scale in salita o discesa. Qui lo
si perturba in modo controllato, una cosa alla volta:

  room_walk_P : nelle stanze, P% delle finestre e' di una persona che cammina
                (0.6-1.2 m/s, direzione orizzontale casuale: lo stesso moto degli spazi aperti)
  pause_P     : in corridoi, spazi aperti e scale, P% delle finestre e' di una persona ferma
                (lo stesso moto quasi statico delle stanze)
  speed_S     : tutte le velocita' moltiplicate per S% (popolazione piu' lenta o piu' rapida)
  axis_G      : nei corridoi la direzione devia dall'asse di un angolo gaussiano con sigma G gradi
  behav       : room_walk_25 + pause_25 + axis_15 insieme

Per ogni schema si misurano due cose (LOBO):
  m = addestramento e test con lo stesso schema  -> quanta informazione resta
  d = addestramento col modello 'zone', test con lo schema -> cosa succede se le persone si
      comportano diversamente da come ipotizzato in addestramento

Canary: i coefficienti ricalcolati dai cammini col modello 'zone' e col modello 'uniform' devono
riprodurre i valori del benchmark (0.694 e 0.332 con phi+).
"""
import os, numpy as np
from mp3d_paths import load_paths, anchor_channel
from mp3d_robust import feats10, lobo, REPS, CLASSES, _subsample
from sionna_semantic import synth_csi_window


# ------------------------------------------------------------------ schemi di moto
def _still(rng, n):
    v = rng.normal(0, 0.15, (n, 3)); v[:, 2] = 0; return v

def _walk(rng, n, lo=0.6, hi=1.2):
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1) * rng.uniform(lo, hi, n)[:, None]

def _room_walk(V, zt, rng, p):
    V = V.copy(); i = np.where(zt == 'room')[0]; i = i[rng.random(len(i)) < p]
    V[i] = _walk(rng, len(i)); return V

def _pause(V, zt, rng, p):
    V = V.copy(); i = np.where(zt != 'room')[0]; i = i[rng.random(len(i)) < p]
    V[i] = _still(rng, len(i)); return V

def _axis(V, zt, rng, sigma_deg):
    V = V.copy(); i = np.where(zt == 'corridor')[0]
    t = np.deg2rad(rng.normal(0, sigma_deg, len(i))); c, s = np.cos(t), np.sin(t)
    x, y = V[i, 0].copy(), V[i, 1].copy()
    V[i, 0] = c * x - s * y; V[i, 1] = s * x + c * y; return V

MODELS = {
    'zone':         lambda P, rng: P.vel_zone.astype(float),
    'uniform':      lambda P, rng: P.vel_uniform.astype(float),
    'room_walk_25': lambda P, rng: _room_walk(P.vel_zone.astype(float), P.ztype, rng, 0.25),
    'room_walk_50': lambda P, rng: _room_walk(P.vel_zone.astype(float), P.ztype, rng, 0.50),
    'pause_25':     lambda P, rng: _pause(P.vel_zone.astype(float), P.ztype, rng, 0.25),
    'pause_50':     lambda P, rng: _pause(P.vel_zone.astype(float), P.ztype, rng, 0.50),
    'speed_70':     lambda P, rng: 0.7 * P.vel_zone.astype(float),
    'speed_130':    lambda P, rng: 1.3 * P.vel_zone.astype(float),
    'axis_15':      lambda P, rng: _axis(P.vel_zone.astype(float), P.ztype, rng, 15.0),
    'axis_30':      lambda P, rng: _axis(P.vel_zone.astype(float), P.ztype, rng, 30.0),
    'behav':        lambda P, rng: _axis(_pause(_room_walk(P.vel_zone.astype(float), P.ztype, rng, 0.25),
                                                P.ztype, rng, 0.25), P.ztype, rng, 15.0),
}

def velocities(P, model, seed=0):
    """Velocita' (N,3) dello schema `model` per tutte le ancore della cache. Deterministico."""
    V = MODELS[model](P, np.random.default_rng([seed, list(MODELS).index(model)]))
    assert V.shape == (P.N, 3) and np.isfinite(V).all()
    return V


# ------------------------------------------------------------------ coefficienti per schema (cache per edificio)
def compute_building_motion(paths_npz, cache_dir, models=None, max_per_class=400, seed=0, verbose=True):
    """Dieci coefficienti del paper per ogni schema di moto, risintetizzando dai cammini.
    Cache incrementale: motion_<edificio>.npz (uno schema nuovo non ricalcola gli altri)."""
    models = list(models or MODELS)
    name = os.path.basename(paths_npz).replace('_paths.npz', '')
    cache = os.path.join(cache_dir, f'motion_{name}.npz'); out = {}
    if os.path.exists(cache):
        c = np.load(cache, allow_pickle=True)
        if int(c['max_per_class']) == int(max_per_class or 0): out = {k: c[k] for k in c.files}
    todo = [m for m in models if f'F_{m}' not in out]
    if not todo: return out
    P = load_paths(paths_npz)
    idx = _subsample(P.ztype, max_per_class, np.random.default_rng(seed))
    V = {m: velocities(P, m, seed) for m in todo}
    for m in todo: out[f'F_{m}'] = np.zeros((len(idx), 10)); out[f'speed_{m}'] = np.linalg.norm(V[m][idx], axis=1)
    for j, i in enumerate(idx):
        a, tau, dep = anchor_channel(P, i)
        for m in todo:
            H = synth_csi_window(a, tau, dep, V[m][i], fc=P.fc, n_sub=P.n_sub, W=P.W)
            rng = np.random.default_rng([seed, int(i), list(MODELS).index(m)])
            H = H + (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) * P.noise_rel * np.abs(H).mean()
            out[f'F_{m}'][j] = feats10(H)
    out.update(ztype=P.ztype[idx], zinst=np.asarray(P.zinst)[idx].astype(int),
               building=np.array([str(P.building)] * len(idx)), index=idx, max_per_class=int(max_per_class or 0))
    os.makedirs(cache_dir, exist_ok=True); np.savez_compressed(cache, **out)
    if verbose: print(f'  {name:<16} {len(idx):5d} finestre | schemi calcolati: {len(todo)}', flush=True)
    return out

def stack(parts):
    keys = [k for k in parts[0] if k != 'max_per_class']
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


# ------------------------------------------------------------------ tabelle
def describe(S, models):
    """Velocita' media per classe in ogni schema: serve a leggere la tabella H."""
    print('\n===== H0. Velocita\' media per classe [m/s] =====')
    print(f'{"schema":<14}' + ''.join(f'{c:>10}' for c in CLASSES))
    for m in models:
        print(f'{m:<14}' + ''.join(f'{S[f"speed_{m}"][S["ztype"] == c].mean():10.2f}' for c in CLASSES))

def sweep_motion(S, models, rep='phi+ (10)', expect=None, tol=0.03):
    """m = stesso schema in addestramento e test; d = addestrato su 'zone', provato sullo schema.
    expect: {schema: accuratezza attesa} per il canary (es. {'zone': 0.694, 'uniform': 0.332})."""
    cols = REPS[rep]; zt, b = S['ztype'], S['building']
    print(f'\n===== H. Schemi di moto | {rep}, LOBO, caso {1/len(np.unique(zt)):.2f} =====')
    print('m = stesso schema in addestramento e test; d = addestrato su \'zone\', provato sullo schema')
    print(f'{"schema":<14}{"m":>8}{"d":>8}   richiamo per classe con m: ' + ' '.join(f'{c[:5]:>6}' for c in CLASSES))
    rows = []
    for m in models:
        am, rm = lobo(S[f'F_{m}'], S[f'F_{m}'], zt, b, cols)
        ad, _ = lobo(S['F_zone'], S[f'F_{m}'], zt, b, cols)
        rows.append(dict(model=m, matched=am, deployed=ad, **{f'recall_{c}': float(rm.get(c, np.nan)) for c in CLASSES}))
        print(f'{m:<14}{am:8.3f}{ad:8.3f}' + ' ' * 31 + ' '.join(f'{rm.get(c, np.nan):6.2f}' for c in CLASSES), flush=True)
    for m, v in (expect or {}).items():
        got = next(r['matched'] for r in rows if r['model'] == m)
        assert abs(got - v) < tol, f'canary: schema {m} da\' {got:.3f}, il benchmark {v:.3f}'
        print(f'[canary] {m}: {got:.3f} (benchmark {v:.3f})')
    return rows

def save_rows(rows, path):
    keys = list(rows[0])
    with open(path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows: f.write(','.join(r[k] if isinstance(r[k], str) else f'{r[k]:.4f}' for k in keys) + '\n')


# ------------------------------------------------------------------ riferimento: la velocita' vera, senza CSI
def true_velocity_features(S, paths_dir, models, seed=0):
    """[|v|, |v_z|] VERI di ogni finestra del sottocampione, per ogni schema (nessun CSI).
    Canary: |v| deve coincidere con la velocita' salvata nella cache dei coefficienti."""
    class _Stub: pass
    out = {m: np.zeros((len(S['ztype']), 2)) for m in models}
    for b in np.unique(S['building']):
        d = np.load(os.path.join(paths_dir, f'{b}_paths.npz'), allow_pickle=True)
        P = _Stub(); P.vel_zone, P.vel_uniform = d['vel_zone'], d['vel_uniform']
        P.ztype = np.array([str(z) for z in d['ztype']]); P.N = len(P.ztype)
        rows = np.where(S['building'] == b)[0]; idx = S['index'][rows]
        for m in models:
            V = velocities(P, m, seed)[idx]
            out[m][rows] = np.stack([np.linalg.norm(V, axis=1), np.abs(V[:, 2])], 1)
            assert np.allclose(out[m][rows, 0], S[f'speed_{m}'][rows], atol=1e-9), f'{b}/{m}: velocita\' non allineate alla cache'
    return out

def _lobo_with(F, zt, b, make):
    from sklearn.metrics import balanced_accuracy_score, recall_score
    classes = [c for c in CLASSES if (zt == c).any()]
    y = np.array([classes.index(c) for c in zt]); pred = np.empty_like(y)
    for bb in np.unique(b):
        tr, te = b != bb, b == bb
        pred[te] = make().fit(F[tr], y[tr]).predict(F[te])
    return float(balanced_accuracy_score(y, pred)), recall_score(y, pred, average=None, labels=range(len(classes)))

def _linear():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced'))

def _boosted():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, class_weight='balanced', random_state=0)

def oracle_report(S, paths_dir, models=('zone', 'uniform', 'room_walk_50', 'pause_50', 'behav'),
                  boosted_models=('zone', 'uniform', 'behav'), seed=0):
    """Il CSI aggiunge informazione rispetto alla sola velocita'?
       PRISM        = dieci coefficienti (solo CSI)
       vel          = velocita' vera |v| della finestra (nessun CSI): quello che darebbe un tachimetro perfetto
       vel+vz       = |v| e componente verticale |v_z|
       vel+PRISM    = |v| piu' i dieci coefficienti: se supera 'vel', il CSI aggiunge informazione
    Classificatore lineare (quello del paper) e, per alcuni schemi, non lineare (gradient boosting)."""
    T = true_velocity_features(S, paths_dir, models, seed); zt, b = S['ztype'], S['building']
    rows = []
    for kind, make, mods in (('lineare', _linear, models), ('non lineare', _boosted, boosted_models)):
        print(f'\n===== I. PRISM contro la velocita\' vera | classificatore {kind}, LOBO, stesso schema in addestramento e test =====')
        print(f'{"schema":<14}{"PRISM":>8}{"vel":>8}{"vel+vz":>8}{"vel+PRISM":>11}   richiami PRISM | richiami vel')
        for m in mods:
            F = S[f'F_{m}']
            a_p, r_p = _lobo_with(F, zt, b, make); a_v, r_v = _lobo_with(T[m][:, :1], zt, b, make)
            a_z, _ = _lobo_with(T[m], zt, b, make); a_c, _ = _lobo_with(np.concatenate([T[m][:, :1], F], 1), zt, b, make)
            rows.append(dict(classifier=kind, model=m, prism=a_p, speed=a_v, speed_vz=a_z, speed_prism=a_c))
            print(f'{m:<14}{a_p:8.3f}{a_v:8.3f}{a_z:8.3f}{a_c:11.3f}   ' + ' '.join(f'{x:.2f}' for x in r_p) + ' | ' + ' '.join(f'{x:.2f}' for x in r_v), flush=True)
    return rows

def sweep_pooled(S, train_models, test_models, rep='phi+ (10)'):
    """Addestramento sull'unione di piu' schemi (es. tre scale di velocita'), test su ciascuno."""
    cols = REPS[rep]; zt, b = S['ztype'], S['building']
    classes = [c for c in CLASSES if (zt == c).any()]; y = np.array([classes.index(c) for c in zt])
    from sklearn.metrics import balanced_accuracy_score
    pred = {m: np.empty_like(y) for m in test_models}
    for bb in np.unique(b):
        tr, te = b != bb, b == bb
        clf = _linear().fit(np.concatenate([S[f'F_{m}'][tr][:, cols] for m in train_models]), np.tile(y[tr], len(train_models)))
        for m in test_models: pred[m][te] = clf.predict(S[f'F_{m}'][te][:, cols])
    print(f'\n===== J. Addestramento su {list(train_models)} | {rep}, LOBO =====')
    out = {m: float(balanced_accuracy_score(y, pred[m])) for m in test_models}
    for m, v in out.items(): print(f'  test su {m:<14}{v:.3f}')
    return out


# ------------------------------------------------------------------ velocita' misurate su ATC (corridoio e atrio di Osaka)
# Gli schemi 'atc*' sono aggiunti IN CODA a MODELS: l'indice di ogni schema entra nel seme, cosi' gli
# schemi gia' in cache restano identici. Le stanze e le scale tengono il moto del benchmark (ATC non
# ha stanze ne' scale). Prima di usarli: set_atc_hist('<...>/atc/atc_speed_hist.csv').
ATC_HIST = None

def set_atc_hist(path):
    """Legge l'istogramma delle velocita' scritto da atc_speeds.histograms (passo 0.05 m/s)."""
    global ATC_HIST
    import csv
    rows = list(csv.DictReader(open(path)))
    lo = np.array([float(r['v_lo']) for r in rows]); hi = np.array([float(r['v_hi']) for r in rows])
    ATC_HIST = {k: (lo, hi, np.array([float(r[k]) for r in rows])) for k in ('corridoio', 'aperto')}
    for k, (_, _, c) in ATC_HIST.items(): assert c.sum() > 0, f'istogramma ATC vuoto per {k}'
    return {k: dict(windows=int(c.sum()), still=float(c[hi <= 0.2].sum() / c.sum()),
                    median_moving=_hist_median(lo, hi, np.where(lo >= 0.2, c, 0)))
            for k, (lo, hi, c) in ATC_HIST.items()}

def _hist_median(lo, hi, c):
    cc = np.cumsum(c) / c.sum(); j = int(np.searchsorted(cc, 0.5))
    f = (0.5 - (cc[j - 1] if j else 0)) / max(c[j] / c.sum(), 1e-12)
    return float(lo[j] + f * (hi[j] - lo[j]))

def _atc_speed(rng, n, kind):
    assert ATC_HIST is not None, 'chiama prima mp3d_motion.set_atc_hist(percorso di atc_speed_hist.csv)'
    lo, hi, c = ATC_HIST[kind]; j = rng.choice(len(c), n, p=c / c.sum())
    return rng.uniform(lo[j], hi[j])

def _atc(V0, zt, rng):
    """Corridoio: velocita' ATC del corridoio lungo l'asse del benchmark (verso incluso).
       Spazio aperto: velocita' ATC dell'atrio, direzione orizzontale casuale."""
    V = V0.copy()
    i = np.where(zt == 'corridor')[0]
    u = V0[i] / np.maximum(np.linalg.norm(V0[i], axis=1, keepdims=True), 1e-9)
    V[i] = u * _atc_speed(rng, len(i), 'corridoio')[:, None]
    i = np.where(zt == 'open')[0]; a = rng.uniform(0, 2 * np.pi, len(i))
    V[i] = np.stack([np.cos(a), np.sin(a), np.zeros(len(i))], 1) * _atc_speed(rng, len(i), 'aperto')[:, None]
    return V

def _atc_room_walk(V, zt, rng, p):
    """P% delle finestre di stanza e' una persona che cammina alle velocita' ATC dell'atrio."""
    V = V.copy(); i = np.where(zt == 'room')[0]; i = i[rng.random(len(i)) < p]; a = rng.uniform(0, 2 * np.pi, len(i))
    V[i] = np.stack([np.cos(a), np.sin(a), np.zeros(len(i))], 1) * _atc_speed(rng, len(i), 'aperto')[:, None]
    return V

MODELS['atc'] = lambda P, rng: _atc(P.vel_zone.astype(float), P.ztype, rng)
MODELS['atc_behav'] = lambda P, rng: _axis(_atc_room_walk(_atc(P.vel_zone.astype(float), P.ztype, rng),
                                                          P.ztype, rng, 0.25), P.ztype, rng, 15.0)
ATC_MODELS = ('zone', 'atc', 'atc_behav')

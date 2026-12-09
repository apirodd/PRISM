"""
rail5g_speed.py — i coefficienti PRISM leggono la velocita' di un terminale reale?

RAIL-5G (Fraunhofer IIS, CC BY-SA 4.0, https://www.iis.fraunhofer.de/rail-5g): 5G NR reale,
8 unita' radio fisse, SRS a 100 Hz, terminale montato su un robot, posizione di riferimento per
ogni campione. Il robot NON va a velocita' costante: accelera, rallenta nelle curve e si ferma
(dal 4% al 13% del tempo sotto 0.2 m/s, velocita' di crociera 1.0 m/s). E' la configurazione
di PRISM: e' il terminale che si muove, visto da piu' punti di accesso.

PROTOCOLLO PRIMARIO (fissato prima di guardare i risultati; stesse scelte di rail5g_prism.py)
  finestre di W = 32 campioni consecutivi (0.32 s), non sovrapposte, tutte le 8 RU valide,
  campionamento regolare; fase comune fra campioni rimossa (derotazione sequenziale);
  dieci coefficienti del paper (exp_axis1.feats + wh_features), non modificati;
  velocita' vera = lunghezza del tratto percorso nella finestra / durata;
  regressione lineare sui coefficienti standardizzati, una registrazione esclusa a turno.

RIFERIMENTI
  media (nessuna informazione); sola posizione (dove si trova il robot, senza CSI: il robot
  rallenta sempre negli stessi punti); potenza ricevuta e sua variazione nella finestra.

USO: python3 -I rail5g_speed.py /cartella/con/i/take /cartella/cache
"""
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NAMES = ['kappa', 'rho_eff', 'zeta', 'delta', 'mu', 'eta', 'PE', 'rho', 'r', '|lam|']
REPS = {'shape (3)': [0, 1, 2], 'phi (6)': [0, 1, 2, 3, 4, 5], 'phi_WH (7)': [0, 1, 2, 6, 7, 8, 9], 'phi+ (10)': list(range(10))}


def phase_align(X):
    """Annulla la fase comune fra campioni consecutivi (come in rail5g_prism.py)."""
    Y = X.copy()
    for t in range(1, len(Y)): Y[t] *= np.exp(-1j * np.angle(np.vdot(Y[t - 1], Y[t])))
    return Y

def phase_align_per_ru(X, n_ru=8):
    """Variante: la fase e' annullata separatamente per ogni unita' radio."""
    Y = X.reshape(len(X), n_ru, -1).copy()
    for t in range(1, len(Y)):
        Y[t] *= np.exp(-1j * np.angle(np.sum(Y[t - 1].conj() * Y[t], axis=1)))[:, None]
    return Y.reshape(len(X), -1)

def compute(root, cache_dir, W=32, mode='common', verbose=True):
    """Coefficienti e riferimenti per tutte le registrazioni. mode: 'common' | 'per_ru' | 'none'."""
    cache = os.path.join(cache_dir, f'rail5g_speed_W{W}_{mode}.npz')
    if os.path.exists(cache):
        d = np.load(cache); return {k: d[k] for k in d.files}
    import h5py
    from exp_axis1 import feats
    from wh_features import wh_features
    rows = {}
    for p in sorted(glob.glob(os.path.join(root, 'take*.h5'))):
        take = int(os.path.basename(p)[4:-3]); ds = h5py.File(p, 'r')['ds']; n_all = 0
        F, SP, PW, PS, POS = [], [], [], [], []
        for s in range(0, len(ds) - W + 1, W):
            r = ds[s:s + W]; n_all += 1
            if not r['antenna_mask'].all(): continue
            h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1]).reshape(W, -1)
            t = r['timestamp'].astype(float); ref = r['reference'].astype(float)
            if not np.isfinite(h).all() or np.abs(h).max() == 0 or np.max(np.diff(t)) > 0.015: continue
            if r['interpolation_diff'].max() >= 1.0 or not np.isfinite(ref).all(): continue
            X = phase_align(h) if mode == 'common' else phase_align_per_ru(h) if mode == 'per_ru' else h
            F.append(np.concatenate([feats(X), wh_features(X)]))
            SP.append(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum() / (t[-1] - t[0]))
            pw = 10 * np.log10(np.mean(np.abs(h) ** 2, axis=1)); PW.append(pw.mean()); PS.append(pw.std()); POS.append(ref.mean(0))
        part = dict(F=np.array(F), speed=np.array(SP), power_db=np.array(PW), power_std=np.array(PS),
                    pos=np.array(POS), take=np.full(len(F), take))
        for k, v in part.items(): rows.setdefault(k, []).append(v)
        if verbose: print(f'  take {take}: {len(F)} finestre valide su {n_all} | velocita\' media {np.mean(SP):.2f} m/s, sotto 0.1 m/s: {np.mean(np.array(SP) < 0.1):.3f}', flush=True)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    os.makedirs(cache_dir, exist_ok=True); np.savez_compressed(cache, **out)
    return out


# ------------------------------------------------------------------ valutazione
def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)

def _lin():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))

def _gb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=0)

def correlations(S):
    takes = np.unique(S['take'])
    print('\n===== M0. Correlazione di Spearman di ogni coefficiente con la velocita\' vera | per registrazione =====')
    print(f'{"coeff.":<10}' + ''.join(f'{"take "+str(t):>9}' for t in takes) + f'{"mediana":>9}{"segno":>7}')
    out = {}
    for n, v in [(n, S['F'][:, i]) for i, n in enumerate(NAMES)] + [('potenza', S['power_db']), ('pot. std', S['power_std'])]:
        r = [_spearman(v[S['take'] == t], S['speed'][S['take'] == t]) for t in takes]
        out[n] = r; same = 'si\'' if (np.sign(r) == np.sign(np.median(r))).all() else 'no'
        print(f'{n:<10}' + ''.join(f'{x:9.2f}' for x in r) + f'{np.median(r):9.2f}{same:>7}')
    return out

def regression(S, label=''):
    from sklearn.metrics import r2_score
    y, tk = S['speed'], S['take']; takes = np.unique(tk)
    sets = [(f'PRISM {r}', S['F'][:, c], _lin) for r, c in REPS.items()]
    sets += [('mu da solo', S['F'][:, [4]], _lin), ('PRISM phi+ non lineare', S['F'], _gb),
             ('potenza ricevuta', np.stack([S['power_db'], S['power_std']], 1), _gb),
             ('sola posizione (x, y)', S['pos'], _gb),
             ('posizione + PRISM phi+', np.concatenate([S['pos'], S['F']], 1), _gb)]
    base = np.mean([np.mean(np.abs(y[tk == t] - y[tk != t].mean())) for t in takes])
    print(f'\n===== M. Velocita\' dai coefficienti{label} | una registrazione esclusa a turno, {len(y)} finestre =====')
    print(f'velocita\' vera: media {y.mean():.2f} m/s, dev. std {y.std():.2f} | errore assoluto medio predicendo la media: {base:.3f} m/s')
    print(f'{"ingresso":<26}{"Spearman":>10}{"[min, max]":>16}{"R^2":>8}{"[min, max]":>16}{"MAE m/s":>9}')
    rows = []
    for name, Xf, make in sets:
        per = []
        for t in takes:
            tr, te = tk != t, tk == t
            p = make().fit(Xf[tr], y[tr]).predict(Xf[te])
            per.append((_spearman(p, y[te]), r2_score(y[te], p), np.mean(np.abs(p - y[te]))))
        per = np.array(per); m = per.mean(0)
        rows.append(dict(input=name, spearman=m[0], spearman_min=per[:, 0].min(), spearman_max=per[:, 0].max(),
                         r2=m[1], r2_min=per[:, 1].min(), r2_max=per[:, 1].max(), mae=m[2]))
        print(f'{name:<26}{m[0]:10.2f}{f"[{per[:,0].min():.2f}, {per[:,0].max():.2f}]":>16}{m[1]:8.2f}'
              f'{f"[{per[:,1].min():.2f}, {per[:,1].max():.2f}]":>16}{m[2]:9.3f}', flush=True)
    return rows

def still_vs_moving(S, lo=0.1, hi=0.8):
    """Fermo (< lo m/s) contro in marcia (> hi m/s): accuratezza bilanciata, una registrazione esclusa, caso 0.50."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    keep = (S['speed'] < lo) | (S['speed'] > hi); y = (S['speed'][keep] > hi).astype(int); tk = S['take'][keep]
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced'))
    print(f'\n===== N. Fermo (< {lo} m/s, {int((y == 0).sum())} finestre) contro in marcia (> {hi} m/s, {int((y == 1).sum())}) | caso 0.50 =====')
    out = {}
    sets = [(f'PRISM {r}', S['F'][keep][:, c]) for r, c in REPS.items()] + \
           [('potenza ricevuta', np.stack([S['power_db'], S['power_std']], 1)[keep]), ('sola posizione (x, y)', S['pos'][keep])]
    for name, Xf in sets:
        pred = np.zeros_like(y); ok = np.ones(len(y), bool)
        for t in np.unique(tk):
            tr, te = tk != t, tk == t
            if len(np.unique(y[tr])) < 2: ok[te] = False; continue
            pred[te] = mk().fit(Xf[tr], y[tr]).predict(Xf[te])
        out[name] = float(balanced_accuracy_score(y[ok], pred[ok])); print(f'  {name:<26}{out[name]:.3f}')
    return out

def static_floor(S, lo=0.02):
    """Proposizione 3: a terminale fermo i coefficienti di Wiener-Hopf devono stare sul pavimento
    statico previsto (PE 0.86, rho 0.54, r 0.36, |lambda| 0.36), qualunque sia il canale."""
    st, mv = S['speed'] < lo, S['speed'] > 0.8
    print(f'\n===== O. Pavimento statico (Prop. 3) | fermo: {int(st.sum())} finestre sotto {lo} m/s; in marcia: {int(mv.sum())} sopra 0.8 m/s =====')
    print(f'{"coeff.":<10}{"previsto":>10}{"fermo (mediana)":>18}{"[25%, 75%]":>18}{"in marcia":>12}')
    pred = {'PE': 0.858, 'rho': 0.535, 'r': 0.361, '|lam|': 0.362}; out = {}
    for i, n in enumerate(NAMES):
        a, b = S['F'][st, i], S['F'][mv, i]; q = np.percentile(a, [25, 50, 75]); out[n] = (float(q[1]), float(np.median(b)))
        print(f'{n:<10}{(f"{pred[n]:.3f}" if n in pred else "-"):>10}{q[1]:18.3f}{f"[{q[0]:.3f}, {q[2]:.3f}]":>18}{np.median(b):12.3f}')
    return out

def save_rows(rows, path):
    keys = list(rows[0])
    with open(path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows: f.write(','.join(r[k] if isinstance(r[k], str) else f'{r[k]:.4f}' for k in keys) + '\n')


if __name__ == '__main__':
    root, cache = sys.argv[1], sys.argv[2]
    S = compute(root, cache)
    correlations(S); regression(S); still_vs_moving(S); static_floor(S)

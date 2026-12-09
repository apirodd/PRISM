"""
rail5g_prism.py — PRISM su RAIL-5G (Fraunhofer IIS, CC BY-SA 4.0): misure 5G NR reali,
8 unita' radio, SRS a 100 Hz, robot a ~1 m/s, DUE tipi di zona nello stesso sito:
corridoi stretti fra i convogli (take 1,3,4,6) e area aperta (take 2,5).

Dati: https://www.iis.fraunhofer.de/rail-5g  (take<N>.h5, dataset 'ds')

Scelte dichiarate:
  * finestre di W=32 snapshot consecutivi (0.32 s), non sovrapposte, solo con tutte le 8 RU
    valide in ogni snapshot (cosi' D=768 e' costante e la validita' delle RU non entra come indizio);
    variante di controllo min_ru=6: usa le RU valide in tutta la finestra (D variabile, piu' finestre);
  * ALLINEAMENTO DI FASE: fra snapshot consecutivi la fase comune e' casuale (verificato:
    deviazione circolare ~3 rad dell'incremento per-RU, ~0.5-1 rad della differenza fra RU),
    quindi ogni snapshot viene ruotato per annullare la fase comune rispetto al precedente.
    Resta la struttura Doppler DIFFERENZIALE; il Doppler medio e' rimosso. delta e' invariante.
  * protocollo: addestramento su un corridoio e una traiettoria in area aperta, test sull'ALTRO
    corridoio fisico e sull'altra traiettoria in area aperta (l'area aperta del sito e' una sola).

USO:  python3 rail5g_prism.py /percorso/alla/cartella/con/i/take
"""
import sys, os, itertools, numpy as np

CORRIDOR = {1: 'lower', 3: 'upper', 4: 'lower', 6: 'upper'}
OPEN = {2: 'meander', 5: 'serpentine'}


def phase_align(X):
    """Annulla la fase comune fra snapshot consecutivi (derotazione sequenziale)."""
    Y = X.copy()
    for t in range(1, len(Y)):
        Y[t] *= np.exp(-1j * np.angle(np.vdot(Y[t - 1], Y[t])))
    return Y


def load_windows(path, W=32, align=True, max_windows=None, seed=0, min_ru=8, hop=None):
    import h5py
    from exp_axis1 import feats
    from wh_features import wh_features
    ds = h5py.File(path, 'r')['ds']
    n = (len(ds) // W) * W
    F, SP, PW, POS, NR = [], [], [], [], []
    starts = np.arange(0, n - W + 1, hop or W)
    if max_windows and len(starts) > max_windows:
        starts = np.sort(np.random.default_rng(seed).choice(starts, max_windows, replace=False))
    for s in starts:
        r = ds[s:s + W]
        ru = r['antenna_mask'].all(0)                                  # RU valide in TUTTA la finestra
        if ru.sum() < min_ru: continue
        h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1])[:, ru].reshape(W, -1)
        if not np.isfinite(h).all() or np.abs(h).max() == 0: continue
        t = r['timestamp']
        if np.max(np.diff(t)) > 0.015: continue                       # campionamento regolare a 100 Hz
        X = phase_align(h) if align else h
        F.append(np.concatenate([feats(X), wh_features(X)]))
        ref = r['reference']; ok = r['interpolation_diff'].max(1) < 1.0
        sp = np.linalg.norm(ref[-1] - ref[0]) / (t[-1] - t[0]) if ok.all() else np.nan
        SP.append(sp); PW.append(10 * np.log10(np.mean(np.abs(h) ** 2))); POS.append(ref.mean(0)); NR.append(int(ru.sum()))
    return dict(F=np.array(F), speed=np.array(SP), power_db=np.array(PW), pos=np.array(POS), n_ru=np.array(NR, float))


def evaluate(D, cols, label):
    """Addestra su (corridoio a, aperta b), testa su (corridoio dell'altro lato, altra aperta)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score, recall_score
    out = []
    for ct, ot in itertools.product(CORRIDOR, OPEN):
        for ce, oe in itertools.product(CORRIDOR, OPEN):
            if not all(k in D for k in (ct, ot, ce, oe)): continue
            if CORRIDOR[ce] == CORRIDOR[ct] or oe == ot: continue
            get = lambda k: cols(D[k])
            Xtr = np.vstack([get(ct), get(ot)]); ytr = np.r_[np.zeros(len(get(ct))), np.ones(len(get(ot)))]
            Xte = np.vstack([get(ce), get(oe)]); yte = np.r_[np.zeros(len(get(ce))), np.ones(len(get(oe)))]
            ok_tr = np.isfinite(Xtr).all(1); ok_te = np.isfinite(Xte).all(1)
            sc = StandardScaler().fit(Xtr[ok_tr])
            clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(sc.transform(Xtr[ok_tr]), ytr[ok_tr])
            pr = clf.predict(sc.transform(Xte[ok_te]))
            out.append((balanced_accuracy_score(yte[ok_te], pr), *recall_score(yte[ok_te], pr, average=None)))
    out = np.array(out)
    print(f'  {label:34s} BA {out[:,0].mean():.3f} ± {out[:,0].std():.3f}  (min {out[:,0].min():.3f}) | '
          f'recall corridoio {out[:,1].mean():.2f}, aperta {out[:,2].mean():.2f} | {len(out)} combinazioni')
    return out


def main(root, takes=(1, 2, 3, 5, 6), W=32, min_ru=8, hop=None, aligns=(True, False)):
    names = ['kappa', 'rho_eff', 'zeta', 'delta', 'mu', 'eta', 'PE', 'rho_W', 'r', 'mean_abs_lam']
    res = {}
    for align in aligns:
        D = {}
        for k in takes:
            p = os.path.join(root, f'take{k}.h5')
            if os.path.exists(p): D[k] = load_windows(p, W=W, align=align, min_ru=min_ru, hop=hop)
        print(f'\n===== RAIL-5G, corridoio vs area aperta (caso 0.50) | allineamento di fase: {align} =====')
        for k in D:
            z = 'corridoio ' + CORRIDOR[k] if k in CORRIDOR else 'aperta ' + OPEN[k]
            print(f'  take{k} ({z:20s}): {len(D[k]["F"]):5d} finestre | velocita\' mediana '
                  f'{np.nanmedian(D[k]["speed"]):.2f} m/s | ' + ' '.join(f'{n}={v:.3f}' for n, v in zip(names, np.median(D[k]["F"], 0))))
        r = {}
        r['shape'] = evaluate(D, lambda d: d['F'][:, :3], 'forma (3)')
        r['phi'] = evaluate(D, lambda d: d['F'][:, :6], 'phi (6)')
        r['phi_wh'] = evaluate(D, lambda d: d['F'][:, [0, 1, 2, 6, 7, 8, 9]], 'phi_WH (7)')
        r['phi_plus'] = evaluate(D, lambda d: d['F'], 'phi+ (10)')
        r['delta'] = evaluate(D, lambda d: d['F'][:, 3:4], 'solo delta (invariante alla fase)')
        r['speed'] = evaluate(D, lambda d: d['speed'][:, None], 'controllo: sola velocita\' robot')
        r['power'] = evaluate(D, lambda d: d['power_db'][:, None], 'controllo: sola potenza ricevuta')
        if min_ru < 8: r['n_ru'] = evaluate(D, lambda d: d['n_ru'][:, None], 'controllo: solo numero di RU valide')
        res[align] = {k: v.tolist() for k, v in r.items()}
    return res


if __name__ == '__main__':
    main(sys.argv[1])

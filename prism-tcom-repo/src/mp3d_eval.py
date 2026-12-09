"""
mp3d_eval.py — valutazione PRISM su uno o piu' dataset (MP3D multi-edificio o sintetico v2/v3).

Tre protocolli, stesse feature e stesso classificatore del paper
(StandardScaler + LogisticRegression(class_weight='balanced')):
  random : 5 StratifiedShuffleSplit 70/30 (il protocollo attuale del paper — per confronto)
  LOZO   : leave-one-ZONE-out, predizioni raccolte: ogni zona (stanza/corridoio/...) e' testata
           come mai vista; il training contiene sempre tutte le classi
  LOBO   : leave-one-BUILDING-out, predizioni raccolte: ogni edificio e' testato come mai visto
           (richiede >= 2 edifici)
Rappresentazioni: static(3), phi(6) = static+euristiche, phi_WH(7) = static+Wiener-Hopf, phi+(10).

USO:
  from mp3d_eval import load_features, evaluate
  F = load_features(['/content/drive/.../rPc6DW4iMge.npz', ...], cache_dir='/content/drive/.../feat_cache')
  out = evaluate(F)                          # stampa le tre tabelle + confusioni
  # sintetico v2: 2 istanze di corridoio e stanza, ma UNA sola di open e stairs ->
  # LOZO valutabile solo per corridoio e stanza (la funzione lo segnala):
  F = load_features(['/content/drive/MyDrive/semantic_zones_dataset_v2.npz'], cache_dir=...)
  evaluate(F, protocols=('random', 'LOZO'))
"""
import os, numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, recall_score, confusion_matrix

CLASSES = ['corridor', 'open', 'room', 'stairs']

def _features_one(npz_path, cache_dir=None):
    name = os.path.splitext(os.path.basename(npz_path))[0]
    cache = os.path.join(cache_dir, f'feat_{name}.npz') if cache_dir else None
    d = np.load(npz_path, allow_pickle=True)
    if cache and os.path.exists(cache):
        c = np.load(cache, allow_pickle=True)
        assert len(c['stat']) == len(d['ztype']), f'cache {cache} disallineata: cancellala'
        stat, pdyn, wh = c['stat'], c['pdyn'], c['wh']
    else:
        from wh_features import prism_features, batch_wh
        stat, pdyn = prism_features(d['windows'])
        wh = batch_wh(d['windows'])
        if cache:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(cache, stat=stat, pdyn=pdyn, wh=wh)
    building = d['building'] if 'building' in d.files else np.array([name] * len(d['ztype']))
    return {'stat': stat, 'pdyn': pdyn, 'wh': wh, 'ztype': np.array([str(s) for s in d['ztype']]),
            'zinst': d['zinst'].astype(int), 'building': np.array([str(b) for b in building])}

def load_features(npz_paths, cache_dir=None):
    parts = []
    for p in npz_paths:
        f = _features_one(p, cache_dir); parts.append(f)
        print(f'  {os.path.basename(p):<28} {len(f["ztype"]):>5} finestre | ' +
              str({c: int((f['ztype'] == c).sum()) for c in CLASSES if (f['ztype'] == c).any()}))
    F = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    # gruppo-zona univoco tra edifici diversi
    F['zone'] = np.array([f'{b}#{z}' for b, z in zip(F['building'], F['zinst'])])
    return F

def _reps(F):
    return {'static (3)': F['stat'],
            'phi (6)': np.hstack([F['stat'], F['pdyn']]),
            'phi_WH (7)': np.hstack([F['stat'], F['wh']]),
            'phi+ (10)': np.hstack([F['stat'], F['pdyn'], F['wh']])}

def _fit_predict(Z, y, tr, te):
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=3000, class_weight='balanced').fit(sc.transform(Z[tr]), y[tr])
    return clf.predict(sc.transform(Z[te]))

def evaluate(F, protocols=('random', 'LOZO', 'LOBO'), show_confusion=True):
    classes = [c for c in CLASSES if (F['ztype'] == c).any()]
    y = np.array([classes.index(c) for c in F['ztype']])
    nb = len(np.unique(F['building']))
    print(f'\n{len(y)} finestre | {nb} edifici | zone per classe: ' +
          str({c: len(np.unique(F['zone'][y == i])) for i, c in enumerate(classes)}))
    out = {}
    single = [c for i, c in enumerate(classes) if len(np.unique(F['zone'][y == i])) < 2]
    if single and 'LOZO' in protocols:
        print(f'  !! ATTENZIONE: classi con UNA sola zona: {single}. In LOZO, quando quella zona e\' nel test,\n'
              f'     il training non contiene NESSUN esempio della classe: recall = 0 per costruzione.\n'
              f'     Per queste classi il LOZO non e\' valutabile (servono >= 2 zone per classe).')
    for prot in protocols:
        if prot == 'LOBO' and nb < 2:
            print('\n[LOBO] saltato: serve almeno 2 edifici'); continue
        print(f'\n===== {prot} ' + {'random': '(split casuali 70/30 - protocollo attuale del paper)',
              'LOZO': '(una zona alla volta esclusa dal training)',
              'LOBO': '(un edificio alla volta escluso dal training)'}[prot] + f' | chance {1/len(classes):.2f}')
        out[prot] = {}
        for name, Z in _reps(F).items():
            if prot == 'random':
                accs = [balanced_accuracy_score(y[te], _fit_predict(Z, y, tr, te))
                        for tr, te in StratifiedShuffleSplit(5, test_size=0.3, random_state=0).split(Z, y)]
                out[prot][name] = (float(np.mean(accs)), float(np.std(accs)))
                print(f'  {name:<11} {np.mean(accs):.3f} ± {np.std(accs):.3f}')
            else:
                groups = F['zone'] if prot == 'LOZO' else F['building']
                pred = np.empty_like(y)
                for tr, te in LeaveOneGroupOut().split(Z, y, groups):
                    pred[te] = _fit_predict(Z, y, tr, te)
                rec = recall_score(y, pred, average=None, labels=range(len(classes)))
                ba = balanced_accuracy_score(y, pred)
                # dispersione tra edifici (solo LOBO): bal.acc per edificio testato
                extra = ''
                if prot == 'LOBO':
                    per_b = [balanced_accuracy_score(y[F['building'] == b], pred[F['building'] == b])
                             for b in np.unique(F['building'])]
                    extra = f' | per edificio {np.mean(per_b):.3f} ± {np.std(per_b):.3f}'
                    out.setdefault('LOBO_per_building', {})[name] = dict(zip(map(str, np.unique(F['building'])), map(float, per_b)))
                out[prot][name] = {'bal_acc': float(ba), 'recall': dict(zip(classes, map(float, rec))),
                                   'pred': pred}
                print(f'  {name:<11} {ba:.3f}{extra} | recall ' +
                      str({c: round(float(r), 2) for c, r in zip(classes, rec)}))
        if show_confusion and prot != 'random':
            C = confusion_matrix(y, out[prot]['phi+ (10)']['pred'], labels=range(len(classes)))
            Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
            print(f'  confusione phi+ ({prot}), righe = vero:')
            print('             ' + ''.join(f'{c[:8]:>9}' for c in classes))
            for i, c in enumerate(classes): print(f'  {c:<11}' + ''.join(f'{Cn[i, j]:>9.2f}' for j in range(len(classes))))
    return out

"""
rail5g_all_takes.py — numeri del paper su RAIL-5G con tutte le otto registrazioni (9 dicembre 2026).

Usa le cache prodotte da rail5g_speed.py e rail5g_headtohead.py (stesse finestre). Aggiunge:
  A. statistiche per registrazione (finestre, velocita');
  B. metriche sull'insieme delle finestre (pooled) e per registrazione, per i tre allineamenti;
  C. trasferimento fra tipi di zona (corridoi 1,3,4,6 <-> area aperta 2,5; 7 e 8 coprono l'intera area);
  D. SNR nativo stimato con il pavimento di rumore cieco;
  E. file per le figure 5 e 6 e per la tabella III.
USO: python3 -I rail5g_all_takes.py /cartella/take /cartella/cache /cartella/uscita
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rail5g_speed as RS
import rail5g_headtohead as HH

CORR, OPEN, FULL = (1, 3, 4, 6), (2, 5), (7, 8)


def main(root, cache, out):
    os.makedirs(out, exist_ok=True); res = {}
    S = RS.compute(root, cache, mode='common'); y, tk = S['speed'], S['take']; takes = np.unique(tk)
    print('\n===== A. Registrazioni =====')
    res['takes'] = {}
    for t in takes:
        v = y[tk == t]; res['takes'][int(t)] = dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()), max=float(v.max()), below02=float(np.mean(v < 0.2)))
        print(f'  take {t}: {len(v):4d} finestre | media {v.mean():.2f} mediana {np.median(v):.2f} min {v.min():.2f} max {v.max():.2f} | sotto 0.2 m/s {np.mean(v < 0.2):.3f}')
    res['all'] = dict(n=int(len(y)), mean=float(y.mean()), median=float(np.median(y)), min=float(y.min()), max=float(y.max()))
    print(f'  tutte: {len(y)} finestre | media {y.mean():.3f} mediana {np.median(y):.3f} min {y.min():.3f} max {y.max():.3f}')

    print('\n===== B. Allineamento di fase: per registrazione e sull\'insieme =====')
    res['align'] = {}
    for mode in ('common', 'per_ru', 'none'):
        Sm = RS.compute(root, cache, mode=mode)
        assert np.allclose(Sm['speed'], y)
        rows = RS.regression(Sm, f' | allineamento {mode}')
        RS.save_rows(rows, os.path.join(out, f'rail5g_regression_{mode}.csv'))
        p = np.zeros_like(y)
        for t in takes: p[tk == t] = RS._lin().fit(Sm['F'][tk != t], y[tk != t]).predict(Sm['F'][tk == t])
        m = HH._metrics(p, y); res['align'][mode] = dict(per_recording={r['input']: r for r in rows}, pooled=m)
        print(f'  [{mode}] insieme delle finestre, phi+ lineare: MAE {m["mae"]:.4f} R2 {m["r2"]:.3f} Spearman {m["spearman"]:.3f}')
        if mode == 'common':
            for t in takes: np.savetxt(os.path.join(out, f'fig5_take{t}.csv'), np.c_[y[tk == t], p[tk == t]], fmt='%.4f', header='true_speed pred_speed', comments='')
            res['still_vs_moving'] = RS.still_vs_moving(Sm)
            st = RS.static_floor(Sm); res['static_floor'] = st
            res['static_n'] = int((y < 0.02).sum()); res['still_n'] = int((y < 0.1).sum()); res['moving_n'] = int((y > 0.8).sum())
            RS.correlations(Sm)

    print('\n===== C. Trasferimento fra tipi di zona (ridge sui dieci coefficienti) =====')
    from sklearn.metrics import r2_score
    res['transfer'] = {}
    for name, tr_t, te_t in (('corridoi -> aperta', CORR, OPEN), ('aperta -> corridoi', OPEN, CORR), ('corridoi+aperta -> intera area', CORR + OPEN, FULL), ('intera area -> corridoi+aperta', FULL, CORR + OPEN)):
        tr, te = np.isin(tk, tr_t), np.isin(tk, te_t)
        p = RS._lin().fit(S['F'][tr], y[tr]).predict(S['F'][te])
        res['transfer'][name] = dict(r2=float(r2_score(y[te], p)), mae=float(np.mean(np.abs(p - y[te]))), n_train=int(tr.sum()), n_test=int(te.sum()))
        print(f'  {name:<34} R2 {r2_score(y[te], p):.3f} MAE {np.mean(np.abs(p - y[te])):.4f} | {tr.sum()} -> {te.sum()} finestre')

    print('\n===== D. SNR nativo (pavimento di rumore cieco, prism_denoise) =====')
    import h5py
    from prism_denoise import compensated
    H = HH.compute(root, cache, W=32); snr = []
    for t in takes:
        ds = h5py.File(os.path.join(root, f'take{t}.h5'), 'r')['ds']
        for s0 in H['start'][H['take'] == t]:
            r = ds[int(s0):int(s0) + 32]; h = (r['CIR'][:, 0] + 1j * r['CIR'][:, 1]).reshape(32, -1).astype(complex)
            snr.append(compensated(RS.phase_align(h), return_info=True)[1]['snr_db'])
    snr = np.array(snr); res['native_snr'] = dict(mean=float(snr.mean()), median=float(np.median(snr)), q25=float(np.percentile(snr, 25)), q75=float(np.percentile(snr, 75)),
                                                 per_take={int(t): float(np.median(snr[H['take'] == t])) for t in takes})
    print(f'  SNR nativo: media {snr.mean():.2f} dB, mediana {np.median(snr):.2f} dB, [25%, 75%] = [{np.percentile(snr, 25):.1f}, {np.percentile(snr, 75):.1f}]')
    print('  mediana per registrazione: ' + ' '.join(f'{t}:{np.median(snr[H["take"] == t]):.1f}' for t in takes))
    json.dump(res, open(os.path.join(out, 'rail5g_all_takes.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:4])

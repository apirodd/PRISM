"""
atc_reproduce.py — riproduce i numeri ATC citati nel paper dalla giornata campione atc-20121114
(archivio atc-20121114.7z, https://dil.atr.jp/crest2010_HRI/ATC_dataset/), con atc_speeds.py invariato.
Stampa: righe, persone, durata, finestre valide, persone con almeno una finestra valida, area percorribile,
ora di inizio e fine in ora locale di Osaka, poi le tabelle P1-P5.
USO: python3 -I atc_reproduce.py /percorso/atc-20121114.csv /cartella/uscita
"""
import os, sys, json, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atc_speeds as A

def main(csv, out):
    os.makedirs(out, exist_ok=True)
    D = A.load_day(csv)
    jst = datetime.timezone(datetime.timedelta(hours=9))
    t0, t1 = D['t'].min(), D['t'].max()
    print(f'inizio {datetime.datetime.fromtimestamp(t0, jst):%Y-%m-%d %H:%M} | fine {datetime.datetime.fromtimestamp(t1, jst):%H:%M} (ora di Osaka)')
    W = A.windows(D)
    G = A.local_width(A.footprint(W['x'], W['y'], min_count=5))
    res = A.analyse(W, G, out_dir=out)
    area = float(G['mask'].sum() * A.RES ** 2) if 'mask' in G else float('nan')
    summary = dict(rows=int(len(D['t'])), people_rows=int(len(np.unique(D['pid']))), windows=int(len(W['speed'])),
                   people_windows=int(len(np.unique(W['pid']))), hours=float((t1 - t0) / 3600), area_m2=area,
                   start_jst=str(datetime.datetime.fromtimestamp(t0, jst)), end_jst=str(datetime.datetime.fromtimestamp(t1, jst)))
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(os.path.join(out, 'atc_summary.json'), 'w'), indent=1)
    A.aggregation(W, A.zone_of(G, W['x'], W['y']))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

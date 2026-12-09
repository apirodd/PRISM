"""
atc_speeds.py — a che velocita' si muovono davvero le persone in corridoio e in spazio aperto?

Dataset ATC (Brscic, Kanda, Ikeda, Miyashita, IEEE THMS 2013; dil.atr.jp/crest2010_HRI/ATC_dataset):
persone tracciate con sensori di profondita' 3D in un centro commerciale di Osaka, circa 900 m^2 con
un corridoio e un atrio, comportamento spontaneo, 92 giornate. Uso consentito per sola ricerca.
Formato (CSV senza intestazione, una riga per persona e istante):
  tempo [s], id persona, x [mm], y [mm], z [mm], velocita' [mm/s], angolo di moto [rad], angolo del corpo [rad]

COSA SI MISURA (nessun CSI: e' l'anello "il moto reale dipende dalla zona?")
  1. Velocita' su finestre di 0.5 s per persona: spostamento netto / durata.
  2. Larghezza locale dello spazio in ogni punto: diametro del piu' grande cerchio libero che contiene
     il punto. Lo spazio percorribile e' ricavato dalle traiettorie stesse (celle visitate), cosi'
     non serve alcuna planimetria.
  3. Velocita' e frazione di persone ferme in funzione della larghezza locale (risultato primario,
     senza soglie), e per due classi provvisorie: corridoio (stretto) e spazio aperto (largo).
  4. Quanto distingue le due classi un tachimetro ideale (sola velocita', nessun CSI).

SCELTE FISSATE PRIMA DI VEDERE I DATI
  finestra 0.5 s; fermo = sotto 0.2 m/s; corridoio = larghezza locale < 9 m; aperto = almeno 14 m.
  Le soglie di larghezza sono provvisorie: la tabella per fasce di larghezza non ne dipende.
"""
import os, numpy as np

T_WIN = 0.5          # durata della finestra [s]
V_STILL = 0.2        # sotto questa velocita' la persona e' considerata ferma [m/s]
V_MAX = 4.0          # sopra e' un salto del tracciamento [m/s]
RES = 0.25           # lato della cella della griglia [m]
W_CORR, W_OPEN = 9.0, 14.0     # soglie provvisorie di larghezza locale [m]
SPEED_BINS = np.arange(0, 2.5001, 0.05)
WIDTH_BINS = np.array([0, 4, 6, 8, 10, 12, 14, 16, 20, 25, 40.0])
BENCH = {'corridoio': (1.0, 1.6), 'aperto': (0.6, 1.2)}        # intervalli assegnati nel benchmark [m/s]


# ------------------------------------------------------------------ lettura e finestre
def load_day(csv_path, chunksize=4_000_000, verbose=True):
    """-> t [s] float64, pid int64, x, y [m] float32, v [m/s] float32, ordinati per (persona, tempo)."""
    import pandas as pd
    first = open(csv_path).readline().split(',')
    try: float(first[0]); header = None
    except ValueError: header = 0
    assert len(first) >= 6, f'attese almeno 6 colonne, trovate {len(first)}: {first}'
    parts = []
    for ch in pd.read_csv(csv_path, header=header, usecols=[0, 1, 2, 3, 5], names=None if header == 0 else list(range(len(first))),
                          dtype={0: np.float64, 1: np.int64, 2: np.float32, 3: np.float32, 5: np.float32}, chunksize=chunksize):
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True); df.columns = ['t', 'pid', 'x', 'y', 'v']
    t = df['t'].to_numpy(np.float64)
    if np.nanmedian(t) > 1e11: t = t / 1000.0                    # tempo in millisecondi
    o = np.lexsort((t, df['pid'].to_numpy()))
    out = dict(t=t[o], pid=df['pid'].to_numpy()[o], x=df['x'].to_numpy()[o] / 1000.0, y=df['y'].to_numpy()[o] / 1000.0,
               v=df['v'].to_numpy()[o] / 1000.0)
    if verbose:
        same = out['pid'][1:] == out['pid'][:-1]; dt = np.diff(out['t'])[same]
        print(f'  {len(t):,} righe | {len(np.unique(out["pid"])):,} persone | passo mediano {np.median(dt)*1e3:.0f} ms '
              f'({1/np.median(dt):.0f} Hz) | durata {(t.max()-t.min())/3600:.1f} h | '
              f'x [{out["x"].min():.0f}, {out["x"].max():.0f}] m, y [{out["y"].min():.0f}, {out["y"].max():.0f}] m', flush=True)
    return out

def windows(D, T=T_WIN, min_dur=0.6, min_n=3, verbose=True):
    """Finestre di T secondi per persona. Velocita' = spostamento netto / durata.
    min_dur e' la frazione minima di T coperta dai campioni della finestra."""
    t, pid = D['t'], D['pid']
    newp = np.r_[True, pid[1:] != pid[:-1]]
    t0 = t[np.flatnonzero(newp)][np.cumsum(newp) - 1]              # primo istante della persona
    b = np.floor((t - t0) / T).astype(np.int64)
    chg = np.r_[True, (pid[1:] != pid[:-1]) | (b[1:] != b[:-1])]
    s = np.flatnonzero(chg); e = np.r_[s[1:], len(t)] - 1; n = e - s + 1
    dur = t[e] - t[s]
    dx, dy = D['x'][e] - D['x'][s], D['y'][e] - D['y'][s]
    ok = (n >= min_n) & (dur >= min_dur * T)
    speed = np.full(len(s), np.nan); speed[ok] = np.hypot(dx[ok], dy[ok]) / dur[ok]
    vtr = np.add.reduceat(D['v'].astype(np.float64), s) / n          # velocita' media data dal tracciatore
    jump = ok & (speed > V_MAX); keep = ok & ~jump
    W = dict(pid=pid[s][keep], t=((t[s] + t[e]) / 2)[keep], x=((D['x'][s] + D['x'][e]) / 2)[keep].astype(np.float32),
             y=((D['y'][s] + D['y'][e]) / 2)[keep].astype(np.float32), speed=speed[keep].astype(np.float32),
             v_tracker=vtr[keep].astype(np.float32))
    if verbose:
        print(f'  {len(s):,} finestre da {T} s | valide {keep.sum():,} | scartate: incomplete {int((~ok).sum()):,}, salti {int(jump.sum()):,} | '
              f'correlazione con la velocita\' del tracciatore {np.corrcoef(W["speed"], W["v_tracker"])[0,1]:.3f}', flush=True)
    return W


# ------------------------------------------------------------------ geometria dalle traiettorie
def footprint(x, y, res=RES, min_count=5, smooth_m=0.75, close_m=0.5, min_area=10.0):
    """Spazio percorribile = celle con almeno min_count finestre nel loro intorno di smooth_m;
    piccoli buchi chiusi; si tengono le componenti connesse di almeno min_area m^2."""
    from scipy import ndimage as ndi
    x0, y0 = np.floor(x.min()) - 1, np.floor(y.min()) - 1
    nx, ny = int(np.ceil((x.max() - x0) / res)) + 4, int(np.ceil((y.max() - y0) / res)) + 4
    H = np.zeros((nx, ny), np.int32)
    np.add.at(H, (((x - x0) / res).astype(int), ((y - y0) / res).astype(int)), 1)
    k = max(1, int(round(smooth_m / res)))
    Hs = ndi.uniform_filter(H.astype(np.float64), size=k, mode='constant') * k * k     # finestre nell'intorno
    r = int(round(close_m / res)); yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    mask = ndi.binary_closing(Hs >= min_count, structure=(xx ** 2 + yy ** 2 <= r * r))
    lab, n = ndi.label(mask)
    if n > 1:
        area = ndi.sum(mask, lab, range(1, n + 1)) * res * res
        mask = np.isin(lab, 1 + np.flatnonzero(area >= min_area))
    return dict(mask=mask, count=H, x0=x0, y0=y0, res=res)

def local_width(G, r_max=20.0, step=0.25):
    """Larghezza locale [m]: diametro del piu' grande cerchio libero che contiene la cella."""
    from scipy import ndimage as ndi
    mask, res = G['mask'], G['res']
    edt = ndi.distance_transform_edt(mask) * res
    width = np.zeros(mask.shape, np.float32)
    for r in np.arange(step, min(r_max, edt.max()) + 1e-9, step):
        core = edt >= r
        if not core.any(): break
        opened = (ndi.distance_transform_edt(~core) * res <= r) & mask
        width[opened] = 2 * r
    G = dict(G); G['width'] = width
    return zone_map(G)

def zone_map(G, w_corr=W_CORR, w_open=W_OPEN, buffer_m=4.0):
    """Zona per cella: -1 fuori, 0 corridoio, 1 intermedio, 2 aperto, 3 bordo dello spazio aperto.
    Negli angoli e lungo le pareti di uno spazio largo il cerchio libero e' piccolo: quelle celle
    (entro buffer_m dallo spazio aperto) NON sono corridoio e vanno in una classe a parte."""
    from scipy import ndimage as ndi
    mask, width = G['mask'], G['width']
    z = np.full(mask.shape, -1, np.int8); z[mask] = 1
    z[mask & (width < w_corr)] = 0; opn = mask & (width >= w_open); z[opn] = 2
    if opn.any():
        near = ndi.distance_transform_edt(~opn) * G['res'] <= buffer_m
        z[mask & ~opn & near] = 3
    G = dict(G); G['zone'] = z
    return G

def lookup(G, x, y):
    i = np.clip(((x - G['x0']) / G['res']).astype(int), 0, G['mask'].shape[0] - 1)
    j = np.clip(((y - G['y0']) / G['res']).astype(int), 0, G['mask'].shape[1] - 1)
    return G['width'][i, j]

def zone_of(G, x, y):
    """Zona di ogni finestra (vedi zone_map)."""
    i = np.clip(((x - G['x0']) / G['res']).astype(int), 0, G['mask'].shape[0] - 1)
    j = np.clip(((y - G['y0']) / G['res']).astype(int), 0, G['mask'].shape[1] - 1)
    return G['zone'][i, j]


# ------------------------------------------------------------------ tabelle
def _stats(v):
    mv = v[v >= V_STILL]
    q = np.percentile(mv, [10, 25, 50, 75, 90]) if len(mv) else [np.nan] * 5
    return dict(n=len(v), still=float(np.mean(v < V_STILL)), p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4],
                mean_moving=float(mv.mean()) if len(mv) else np.nan, std_moving=float(mv.std()) if len(mv) else np.nan)

def table_width(W, width, zone):
    """Risultato primario: velocita' e frazione di fermi per fascia di larghezza locale.
    Le celle sul bordo dello spazio aperto sono riportate a parte."""
    width = np.where(zone == 3, -1.0, width)
    print('\n===== P1. Velocita\' per fascia di larghezza locale (finestre da 0.5 s) =====')
    print(f'{"larghezza [m]":<16}{"finestre":>11}{"quota":>7}{"fermi":>7}   in movimento: {"10%":>5}{"25%":>6}{"50%":>6}{"75%":>6}{"90%":>6}{"media":>7}')
    rows = []
    for a, b in zip(WIDTH_BINS[:-1], WIDTH_BINS[1:]):
        m = (width > a) & (width <= b) if a > 0 else (width > 0) & (width <= b)
        if m.sum() < 200: continue
        s = _stats(W['speed'][m]); s.update(w_lo=a, w_hi=b, share=m.mean()); rows.append(s)
        print(f'{f"{a:.0f} - {b:.0f}":<16}{s["n"]:>11,}{s["share"]:7.2f}{s["still"]:7.2f}   {"":>14}{s["p10"]:5.2f}{s["p25"]:6.2f}{s["p50"]:6.2f}{s["p75"]:6.2f}{s["p90"]:6.2f}{s["mean_moving"]:7.2f}')
    m = zone == 3
    if m.sum() >= 200:
        s = _stats(W['speed'][m]); s.update(w_lo=-1, w_hi=-1, share=m.mean()); rows.append(s)
        print(f'{"bordo aperto":<16}{s["n"]:>11,}{s["share"]:7.2f}{s["still"]:7.2f}   {"":>14}{s["p10"]:5.2f}{s["p25"]:6.2f}{s["p50"]:6.2f}{s["p75"]:6.2f}{s["p90"]:6.2f}{s["mean_moving"]:7.2f}')
    return rows

def table_zones(W, zone):
    print(f'\n===== P2. Corridoio (larghezza < {W_CORR:.0f} m) contro spazio aperto (almeno {W_OPEN:.0f} m) | soglie provvisorie =====')
    print(f'{"zona":<12}{"finestre":>11}{"fermi":>7}{"0.2-0.7":>9}{"> 0.7":>7}   in movimento: {"10%":>5}{"25%":>6}{"50%":>6}{"75%":>6}{"90%":>6}{"media":>7}{"dev.std":>8}   nel benchmark')
    rows = []
    for k, name in ((0, 'corridoio'), (1, 'intermedio'), (3, 'bordo aperto'), (2, 'aperto')):
        v = W['speed'][zone == k]
        if len(v) < 200: print(f'{name:<12}{len(v):>11,}   troppo poche finestre'); continue
        s = _stats(v); s.update(zone=name, slow=float(np.mean((v >= V_STILL) & (v < 0.7))), walk=float(np.mean(v >= 0.7))); rows.append(s)
        bench = f'{BENCH[name][0]:.1f}-{BENCH[name][1]:.1f} m/s, mai fermi' if name in BENCH else ''
        print(f'{name:<12}{s["n"]:>11,}{s["still"]:7.2f}{s["slow"]:9.2f}{s["walk"]:7.2f}   {"":>14}{s["p10"]:5.2f}{s["p25"]:6.2f}{s["p50"]:6.2f}{s["p75"]:6.2f}{s["p90"]:6.2f}{s["mean_moving"]:7.2f}{s["std_moving"]:8.2f}   {bench}')
    return rows

def tachometer(W, zone, block=10, seed=0):
    """Quanto distingue corridoio da spazio aperto la SOLA velocita' (nessun CSI)?
    Addestramento sulle persone con id pari, prova sulle dispari. Accuratezza bilanciata, caso 0.50.
      a) una finestra da 0.5 s;  b) 5 s consecutivi della stessa persona nella stessa zona
         (velocita' mediana, frazione di fermo, deviazione standard)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score
    m = (zone == 0) | (zone == 2); y = (zone[m] == 2).astype(int); v = W['speed'][m]; pid = W['pid'][m]; t = W['t'][m]
    if min((y == 0).sum(), (y == 1).sum()) < 500:
        print(f'\n===== P3. Tachimetro ideale: NON calcolabile (corridoio {int((y == 0).sum())} finestre, aperto {int((y == 1).sum())}): rivedere le soglie di larghezza =====')
        return {}
    tr, te = pid % 2 == 0, pid % 2 == 1
    mk = lambda: HistGradientBoostingClassifier(max_iter=100, class_weight='balanced', random_state=seed)
    out = {}
    out['finestra 0.5 s'] = float(balanced_accuracy_score(y[te], mk().fit(v[tr, None], y[tr]).predict(v[te, None])))
    # blocchi di `block` finestre consecutive (stessa persona, stessa zona, senza buchi)
    o = np.lexsort((t, pid)); v, y, pid, t = v[o], y[o], pid[o], t[o]
    brk = np.r_[True, (pid[1:] != pid[:-1]) | (y[1:] != y[:-1]) | (np.diff(t) > 1.5 * T_WIN)]
    run = np.cumsum(brk) - 1; pos = np.arange(len(v)) - np.flatnonzero(brk)[run]
    key = run * 100000 + pos // block
    _, s, cnt = np.unique(key, return_index=True, return_counts=True); s = s[cnt == block]
    idx = s[:, None] + np.arange(block)[None, :]; V = v[idx]
    F = np.stack([np.median(V, 1), (V < V_STILL).mean(1), V.std(1)], 1); yb, pb = y[s], pid[s]
    trb, teb = pb % 2 == 0, pb % 2 == 1
    out[f'{block * T_WIN:.0f} s'] = float(balanced_accuracy_score(yb[teb], mk().fit(F[trb], yb[trb]).predict(F[teb])))
    out[f'{block * T_WIN:.0f} s, sola mediana'] = float(balanced_accuracy_score(yb[teb], mk().fit(F[trb][:, :1], yb[trb]).predict(F[teb][:, :1])))
    print('\n===== P3. Tachimetro ideale: corridoio contro spazio aperto dalla sola velocita\' | accuratezza bilanciata, caso 0.50 =====')
    for k, a in out.items(): print(f'  {k:<22}{a:.3f}')
    print(f'  (finestre: {int((y == 0).sum()):,} in corridoio, {int((y == 1).sum()):,} in spazio aperto; blocchi: {len(s):,})')
    return out

def histograms(W, zone, path=None):
    """Distribuzioni di velocita' per zona (passo 0.05 m/s): servono per rifare il benchmark con velocita' misurate."""
    H = np.stack([np.histogram(W['speed'][zone == k], SPEED_BINS)[0] for k in (0, 1, 3, 2)], 1)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('v_lo,v_hi,corridoio,intermedio,bordo_aperto,aperto\n')
            for a, b, h in zip(SPEED_BINS[:-1], SPEED_BINS[1:], H): f.write(f'{a:.2f},{b:.2f},{h[0]},{h[1]},{h[2]},{h[3]}\n')
    return H

def figure(G, W, zone, path):
    """Mappa della larghezza locale, zone e distribuzioni di velocita'. Serve a controllare a occhio la geometria."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ext = [G['x0'], G['x0'] + G['mask'].shape[0] * G['res'], G['y0'], G['y0'] + G['mask'].shape[1] * G['res']]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    wm = np.where(G['mask'], G['width'], np.nan).T
    im = ax[0].imshow(wm, origin='lower', extent=ext, cmap='viridis'); plt.colorbar(im, ax=ax[0], label='larghezza locale [m]')
    ax[0].set_title('Larghezza locale dello spazio percorribile'); ax[0].set_xlabel('x [m]'); ax[0].set_ylabel('y [m]')
    from matplotlib.colors import ListedColormap
    zm = np.where(G['zone'] >= 0, G['zone'], np.nan).astype(float)
    ax[1].imshow(zm.T, origin='lower', extent=ext, cmap=ListedColormap(['tab:blue', 'lightgray', 'tab:red', 'gold']), vmin=-0.5, vmax=3.5, interpolation='nearest')
    ax[1].set_title(f'Zone: blu = corridoio (< {W_CORR:.0f} m), rosso = aperto (>= {W_OPEN:.0f} m),\ngiallo = bordo dello spazio aperto, grigio = intermedio', fontsize=10); ax[1].set_xlabel('x [m]')
    c = (SPEED_BINS[:-1] + SPEED_BINS[1:]) / 2
    for k, name, col in ((0, 'corridoio', 'tab:blue'), (2, 'aperto', 'tab:red')):
        v = W['speed'][zone == k]
        if len(v): ax[2].plot(c, np.histogram(v, SPEED_BINS, density=True)[0], color=col, label=f'{name} (fermi {np.mean(v < V_STILL):.0%})')
    for name, col in (('corridoio', 'tab:blue'), ('aperto', 'tab:red')): ax[2].axvspan(*BENCH[name], color=col, alpha=0.08)
    ax[2].set_xlabel('velocita\' [m/s]'); ax[2].set_ylabel('densita\''); ax[2].legend(); ax[2].set_title('Velocita\' misurate (bande: intervalli del benchmark)')
    plt.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True); plt.savefig(path, dpi=110); plt.close(fig)
    return path

def analyse(W, G, out_dir=None, label=''):
    width = lookup(G, W['x'], W['y']); zone = zone_of(G, W['x'], W['y'])
    a = G['mask'].sum() * G['res'] ** 2; ar = lambda k: (G['zone'] == k).sum() * G['res'] ** 2
    print(f'\nSpazio percorribile: {a:.0f} m2 | larghezza locale massima {G["width"].max():.1f} m | '
          f'corridoio {ar(0):.0f} m2, intermedio {ar(1):.0f} m2, bordo aperto {ar(3):.0f} m2, aperto {ar(2):.0f} m2 | '
          f'finestre fuori dallo spazio percorribile: {np.mean(zone < 0):.3f}')
    if np.mean(zone < 0) > 0.05: print('ATTENZIONE: piu\' del 5% delle finestre cade fuori dallo spazio percorribile ricostruito')
    res = dict(width=table_width(W, width, zone), zones=table_zones(W, zone), tachometer=tachometer(W, zone))
    if out_dir:
        histograms(W, zone, os.path.join(out_dir, f'atc_speed_hist{label}.csv'))
        res['figure'] = figure(G, W, zone, os.path.join(out_dir, f'atc_zones{label}.png'))
    return res


# ------------------------------------------------------------------ aggregazione e controllo fra corridoi
V_LOW = 0.5          # sotto questa velocita' la finestra appartiene al modo lento (fermo o quasi) [m/s]

def _bags(speed, pid, N, n_bags, rng):
    """n_bags insiemi di N finestre, ciascuna di una persona diversa. Per ogni insieme:
    [quota nel modo lento, mediana delle finestre in cammino, media, deviazione standard]."""
    o = np.argsort(pid, kind='stable'); sp = speed[o]
    u, start, cnt = np.unique(pid[o], return_index=True, return_counts=True)
    if len(u) < N: return np.zeros((0, 4))
    F = np.zeros((n_bags, 4))
    for b in range(n_bags):
        k = rng.choice(len(u), N, replace=False)
        v = sp[start[k] + rng.integers(0, cnt[k])]
        w = v[v >= V_LOW]
        F[b] = [(v < V_LOW).mean(), np.median(w) if len(w) else 0.0, v.mean(), v.std()]
    return F

def _pair_accuracy(sa, pa, sb, pb, N, n_bags=1500, seed=0):
    """Due luoghi A e B distinti dalla sola velocita' di N passanti. Addestramento sulle persone
    con id pari, prova sulle dispari. Accuratezza bilanciata, caso 0.50."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng([seed, N])
    tr = [_bags(s[p % 2 == 0], p[p % 2 == 0], N, n_bags, rng) for s, p in ((sa, pa), (sb, pb))]
    te = [_bags(s[p % 2 == 1], p[p % 2 == 1], N, n_bags, rng) for s, p in ((sa, pa), (sb, pb))]
    if min(len(x) for x in tr + te) == 0: return np.nan
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.vstack(tr), np.r_[np.zeros(len(tr[0])), np.ones(len(tr[1]))])
    return float(balanced_accuracy_score(np.r_[np.zeros(len(te[0])), np.ones(len(te[1]))], clf.predict(np.vstack(te))))

def corridor_parts(W, zone, parts=None):
    """Tratti di corridoio fisicamente distinti del sito ATC, letti dalla figura delle zone:
    braccio est (x > 8 m), braccio ovest (x < -22 m, y < 10 m), ramo nord (y > 12 m)."""
    c = zone == 0; x, y = W['x'], W['y']
    parts = parts or {'corridoio est': c & (x > 8), 'corridoio ovest': c & (x < -22) & (y < 10), 'corridoio nord': c & (y > 12)}
    return parts

def aggregation(W, zone, Ns=(1, 5, 20, 50, 100, 200)):
    """Due domande:
      1. aggregando la velocita' di N passanti nello stesso luogo, corridoio e spazio aperto si distinguono?
      2. CONTROLLO: due tratti di corridoio fra loro si distinguono altrettanto? Se si', la differenza
         e' del luogo e non del tipo di zona."""
    P = corridor_parts(W, zone); P['aperto'] = zone == 2; P['corridoio (tutto)'] = zone == 0
    print('\n===== P4. Finestre e velocita\' per luogo =====')
    print(f'{"luogo":<20}{"finestre":>10}{"persone":>9}{"modo lento":>12}{"mediana in cammino":>20}')
    for k, m in P.items():
        v = W['speed'][m]; w = v[v >= V_LOW]
        print(f'{k:<20}{int(m.sum()):>10,}{len(np.unique(W["pid"][m])):>9,}{(v < V_LOW).mean():12.2f}{(np.median(w) if len(w) else np.nan):20.2f}')
    pairs = [('corridoio (tutto)', 'aperto'), ('corridoio est', 'aperto'), ('corridoio ovest', 'aperto'), ('corridoio nord', 'aperto'),
             ('corridoio est', 'corridoio ovest'), ('corridoio est', 'corridoio nord'), ('corridoio ovest', 'corridoio nord')]
    print('\n===== P5. Due luoghi distinti dalla sola velocita\' di N passanti | accuratezza bilanciata, caso 0.50 =====')
    print(f'{"coppia":<38}' + ''.join(f'{"N="+str(n):>8}' for n in Ns))
    rows = []
    for a, b in pairs:
        if min(P[a].sum(), P[b].sum()) < 2000: continue
        acc = [_pair_accuracy(W['speed'][P[a]], W['pid'][P[a]], W['speed'][P[b]], W['pid'][P[b]], n) for n in Ns]
        rows.append(dict(a=a, b=b, **{f'N{n}': v for n, v in zip(Ns, acc)}))
        print(f'{a + " / " + b:<38}' + ''.join(f'{v:8.3f}' for v in acc), flush=True)
    print('Le prime righe sono coppie di TIPO diverso; le ultime tre sono corridoio contro corridoio (controllo).')
    print('Un valore sotto 0.50 significa che la differenza appresa su meta\' delle persone non si ritrova sull\'altra meta\'.')
    return rows

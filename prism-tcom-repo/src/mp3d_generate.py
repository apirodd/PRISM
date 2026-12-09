"""
mp3d_generate.py — genera il dataset PRISM da una scena MP3D convertita.

Usa la pipeline IDENTICA a GENERAZIONE_dataset (v2/v3): AP come Receiver con array 2x4,
utente come Transmitter, PathSolver di Sionna RT, sintesi Doppler con synth_csi_window
(da sionna_semantic.py, invariata). Collaudato con Sionna RT 2.2 sulla scena del pilota.

Output npz nello STESSO formato di semantic_zones_dataset_v2/v3, piu' chiavi nuove:
  windows (N,W,D) complex64 | ztype (N,) str | zinst (N,) int | pos (N,2) float32
  + building (N,) str | level (N,) int | bs_pos (K,3) | ant_per_bs | n_sub
cosi' exp_axis1 / wh_features / baseline_dl girano senza modifiche.

USO:
  from mp3d_generate import generate
  out = generate('/content/drive/MyDrive/mp3d_scenes/scene_rPc6DW4iMge',
                 out_npz='/content/drive/MyDrive/mp3d_datasets/rPc6DW4iMge.npz')

CONTROLLO A VELOCITA' UNIFORME (velocity_models):
  'zone'        : velocita' per tipo di zona (anchors.npz['vel'], il modello del benchmark)
  'uniform'     : STESSA distribuzione per tutte le classi: modulo U(0.6,1.6) m/s, azimut
                  orizzontale uniforme, nessuna componente verticale. Toglie ogni informazione
                  di classe dal moto: cio' che resta e' la propagazione.
  'uniform_dir' : stesso modulo U(0.6,1.6) per tutte le classi, direzione quella del modello
                  di zona (lungo l'asse nei corridoi e sulle rampe). Separa il contributo della
                  VELOCITA' da quello della DIREZIONE del moto.
  Il ray tracing (la parte costosa) si fa una volta sola; ogni modello costa solo la sintesi.
  Con piu' modelli, l'output del modello m e' out_npz con suffisso _m (es. X_uniform.npz);
  il modello 'zone' mantiene il nome out_npz.

CACHE DEI CAMMINI (save_paths=True):
  salva <out>_paths.npz con, per ogni ancora che ha prodotto una finestra, i cammini tracciati
  (guadagni sulle 8 antenne dell'AP, indice dell'AP, ritardo, direzione di partenza dall'UE).
  Con questo file qualunque modello di moto si risintetizza in secondi, senza ray tracing
  (mp3d_paths.resynthesize), e le predizioni teoriche si verificano sui cammini reali
  (mp3d_paths.theory_check). I cammini sotto -70 dB rispetto al piu' forte dell'ancora sono
  scartati (energia trascurabile; l'uguaglianza con le finestre salvate e' verificata a valle).
"""
import os, time, json, numpy as np

def _has_cuda():
    try:
        import drjit as dr; return dr.has_backend(dr.JitBackend.CUDA)
    except Exception:
        return False

def _dep_unit_vectors(theta_t, phi_t):
    th = np.asarray(theta_t).ravel(); ph = np.asarray(phi_t).ravel()
    return np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], axis=1)

def generate(scene_dir, out_npz, fc=3.5e9, n_sub=32, W=32, max_depth=5,
             samples_per_src=int(1e6), diffuse=False, noise_rel=0.03,
             velocity_models=('zone',), save_paths=False,
             max_anchors=None, seed=0, checkpoint_every=50):
    from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver
    from sionna_semantic import synth_csi_window
    building = os.path.basename(os.path.normpath(scene_dir)).replace('scene_', '')

    # ---------- scena + array (identico a GENERAZIONE_dataset)
    import mitsuba as mi
    if not (mi.variant() or '').endswith('mono_polarized'):   # es. dopo un convert() nello stesso processo
        mi.set_variant('cuda_ad_mono_polarized' if 'cuda_ad_mono_polarized' in mi.variants() and _has_cuda()
                       else 'llvm_ad_mono_polarized')
        print('[gen] variante Mitsuba ripristinata:', mi.variant())
    scene = load_scene(os.path.join(scene_dir, 'scene.xml')); scene.frequency = fc
    mats = {o.radio_material.name for o in scene.objects.values()}
    assert all(m.startswith('itu_') for m in mats), f'materiali non ITU: {mats}'
    scene.rx_array = PlanarArray(num_rows=2, num_cols=4, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern='iso', polarization='V')
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern='iso', polarization='V')
    for r in list(scene.receivers): scene.remove(r)
    A = np.load(os.path.join(scene_dir, 'anchors.npz'))
    BS = A['ap_pos']
    for i, p in enumerate(BS): scene.add(Receiver(f'bs{i}', position=[float(x) for x in p]))
    N_BS, APB = len(BS), 8; M = N_BS*APB; EXP_W = M*n_sub
    solver = PathSolver()

    order = np.arange(len(A['pos']))
    if max_anchors: order = np.random.default_rng(seed).permutation(order)[:max_anchors]
    rng = np.random.default_rng(seed)
    # ---------- velocita' per modello (estratte PRIMA del loop, con seme fisso: riproducibili)
    velocity_models = tuple(velocity_models)
    assert all(m in ('zone', 'uniform', 'uniform_dir') for m in velocity_models), velocity_models
    rv = np.random.default_rng(seed + 1)
    nA = len(A['pos'])
    speed_u = rv.uniform(0.6, 1.6, nA)                      # stessa distribuzione per TUTTE le classi
    az = rv.uniform(0, 2*np.pi, nA)
    dir_u = np.stack([np.cos(az), np.sin(az), np.zeros(nA)], 1)
    vz = np.asarray(A['vel'], float)
    nz = np.linalg.norm(vz, axis=1, keepdims=True)
    dir_z = np.where(nz > 1e-9, vz/np.maximum(nz, 1e-9), dir_u)   # direzione del modello di zona
    VEL = {'zone': vz, 'uniform': dir_u*speed_u[:, None], 'uniform_dir': dir_z*speed_u[:, None]}
    for m in velocity_models:                                # canarini: nessuna informazione di classe nel modulo
        if m != 'zone':
            sp = np.linalg.norm(VEL[m], axis=1)
            for c in np.unique(A['ztype']):
                nc = int((A['ztype'] == c).sum())            # tolleranza 4 sigma della media campionaria di U(0.6,1.6)
                assert abs(sp[A['ztype'] == c].mean() - 1.1) < 4*0.2887/np.sqrt(nc) + 1e-9, (m, c, nc, sp[A['ztype'] == c].mean())
    Wg = {m: [] for m in velocity_models}
    Tg, Ig, Pg, Lg, skipped, t_rt = [], [], [], [], 0, []
    PA, PAP, PTAU, PDEP, PPTR, PIDX = [], [], [], [], [0], []      # cache dei cammini (save_paths)
    t_start = time.time()
    print(f'[gen] {building}: {len(order)} ancore | {N_BS} AP x {APB} ant | D={EXP_W} | '
          f'max_depth={max_depth} samples={samples_per_src:.0e}', flush=True)

    for k, n in enumerate(order):
        try:
            for t in list(scene.transmitters): scene.remove(t)
            scene.add(Transmitter('ue', position=[float(x) for x in A['pos'][n]]))
            t0 = time.time()
            paths = solver(scene, max_depth=max_depth, samples_per_src=samples_per_src,
                           specular_reflection=True, diffuse_reflection=diffuse)
            t_rt.append(time.time()-t0)
            a = np.squeeze(np.asarray(paths.a[0]) + 1j*np.asarray(paths.a[1]))
            if a.ndim != 3 or a.shape[0] != N_BS or a.shape[1] != APB or a.shape[2] == 0:
                skipped += 1; continue
            P = a.shape[2]
            tau = np.asarray(paths.tau).reshape(N_BS, -1)[:, :P]
            th  = np.asarray(paths.theta_t).reshape(N_BS, -1)[:, :P]
            ph  = np.asarray(paths.phi_t).reshape(N_BS, -1)[:, :P]
            a_full = np.zeros((M, N_BS*P), complex); tau_full = np.zeros(N_BS*P); dep = np.zeros((N_BS*P, 3))
            for i in range(N_BS):
                sl = slice(i*P, (i+1)*P)
                a_full[i*APB:(i+1)*APB, sl] = a[i]; tau_full[sl] = tau[i]
                dep[sl] = _dep_unit_vectors(th[i], ph[i])
            Hs = {}
            for m in velocity_models:
                H = synth_csi_window(a_full, tau_full, dep, VEL[m][n], fc=fc, n_sub=n_sub, W=W)
                if H.shape != (W, EXP_W) or not np.isfinite(H).all() or np.abs(H).max() == 0:
                    Hs = None; break
                H = H + (rng.standard_normal(H.shape)+1j*rng.standard_normal(H.shape))*noise_rel*np.abs(H).mean()
                Hs[m] = H.astype(np.complex64)
            if Hs is None:
                skipped += 1; continue
            for m in velocity_models: Wg[m].append(Hs[m])
            if save_paths:
                pw = (np.abs(a) ** 2).sum(1)                         # (N_BS, P) potenza per cammino
                keep = pw > 1e-7 * pw.max()
                bi, pi = np.nonzero(keep)
                PA.append(np.transpose(a, (0, 2, 1))[bi, pi].astype(np.complex64))     # (K, 8)
                PAP.append(bi.astype(np.int16)); PTAU.append(tau[bi, pi].astype(np.float64))
                PDEP.append(np.stack([_dep_unit_vectors(th[i], ph[i]) for i in range(N_BS)])[bi, pi].astype(np.float32))
                PPTR.append(PPTR[-1] + len(bi)); PIDX.append(int(n))
            Tg.append(str(A['ztype'][n])); Ig.append(int(A['zinst'][n]))
            Pg.append(A['pos'][n][:2]); Lg.append(int(A['level'][n]))
        except Exception as e:
            skipped += 1; print(f'  skip {n}: {e!r}', flush=True)
        if (k+1) % checkpoint_every == 0:
            el = time.time()-t_start; eta = el/(k+1)*(len(order)-k-1)
            print(f'  {k+1}/{len(order)} | ok {len(Tg)} | skip {skipped} | '
                  f'rt medio {np.mean(t_rt):.2f}s | ETA {eta/60:.1f} min', flush=True)

    assert Tg, 'nessuna finestra generata'
    Tg = np.array(Tg); Ig = np.array(Ig); Pg = np.array(Pg, np.float32); Lg = np.array(Lg)
    os.makedirs(os.path.dirname(out_npz) or '.', exist_ok=True)
    outs = {}
    for m in velocity_models:
        Wm = np.stack(Wg[m])
        assert Wm.shape[0] == len(Tg) == len(Ig) == len(Pg), 'DISALLINEATO'
        path = out_npz if m == 'zone' else out_npz.replace('.npz', f'_{m}.npz')
        np.savez_compressed(path, windows=Wm, ztype=Tg, zinst=Ig, pos=Pg, level=Lg,
                            building=np.array([building]*len(Tg)), bs_pos=BS,
                            ant_per_bs=APB, n_sub=n_sub, velocity_model=m)
        outs[m] = path
    if save_paths:
        ppath = out_npz.replace('.npz', '_paths.npz')
        idx = np.array(PIDX)
        np.savez_compressed(ppath, a=np.concatenate(PA), ap=np.concatenate(PAP), tau=np.concatenate(PTAU),
                            dep=np.concatenate(PDEP), ptr=np.array(PPTR), anchor=idx,
                            ztype=Tg, zinst=Ig, pos3=np.asarray(A['pos'])[idx].astype(np.float32), level=Lg,
                            vel_zone=VEL['zone'][idx], vel_uniform=VEL['uniform'][idx],
                            vel_uniform_dir=VEL['uniform_dir'][idx], dir_zone=dir_z[idx],
                            n_bs=N_BS, ant_per_bs=APB, n_sub=n_sub, W=W, fc=fc, noise_rel=noise_rel,
                            building=building)
        outs['paths'] = ppath
    summ = {'building': building, 'n': int(len(Tg)), 'skipped': skipped,
            'per_class': {c: int((Tg == c).sum()) for c in np.unique(Tg)},
            'shape': [int(len(Tg)), W, EXP_W], 'rt_mean_s': float(np.mean(t_rt)),
            'total_min': (time.time()-t_start)/60, 'velocity_models': list(velocity_models),
            'files': outs,
            'params': {'max_depth': max_depth, 'samples_per_src': samples_per_src,
                       'diffuse': diffuse, 'fc': fc, 'noise_rel': noise_rel}}
    json.dump(summ, open(out_npz.replace('.npz', '_summary.json'), 'w'), indent=1)
    print(f'[gen] FATTO: {summ}', flush=True)
    return summ

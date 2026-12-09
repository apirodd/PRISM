"""
mp3d_to_sionna.py — CONVERTITORE Matterport3D -> scena Sionna RT + ancore PRISM.

Catena (verificata sui dati reali il 23/10, vedi mp3d_recon.py):
  .ply (mesh annotata) --fsegs.json--> segmento per faccia
  segmento --semseg.segGroups(label_index)--> righe C del .house --> categoria mpcat40
  mpcat40 architetturali --> sottomesh per categoria --> decimazione --> PLY binari
  --> scene.xml Mitsuba (bsdf id = itu_*: Sionna li mappa sui RadioMaterial ITU)
  .house righe R --> regioni PRISM (corridor/room/open/stairs) --> ancore + velocita' di zona
                 --> proposta posizioni AP per livello

Output in <out_dir>/: mesh/<cat>.ply, scene.xml, anchors.npz, meta.json (i gate).
anchors.npz: pos(N,3), vel(N,3), ztype(N) str, zinst(N) int, level(N) int,
             ap_pos(K,3) — pronto per la pipeline Doppler esistente (synth_csi_window):
             su Colab basta load_scene(scene.xml), piazzare gli AP e tracciare le ancore.

Materiali ITU per categoria (DICHIARARE NEL PAPER; modificabili in MATERIAL_MAP):
  wall/column/beam/stairs -> itu_concrete | ceiling -> itu_ceiling_board
  floor -> itu_concrete (solaio) | door -> itu_wood | window -> itu_glass | railing -> itu_metal

USO:
  from mp3d_to_sionna import convert
  meta = convert(root_dati, 'rPc6DW4iMge', out_dir='scene_rPc6DW4iMge',
                 target_faces=250_000, spacing={'corridor':0.5,'stairs':0.4,'room':0.9,'open':0.9})
Gate stampati: facce pre/post per categoria, bbox scena vs bbox .house, ancore per
classe (+ frazione ambigue scartate), collaudo di caricamento Mitsuba.
"""
import os, io, json, glob, zipfile, collections
import numpy as np

ARCH_MPCAT40 = {'wall','floor','ceiling','door','window','column','beam','railing','stairs'}
# NB: tutti i tipi sono DEFINITI a 1-10 GHz in ITU-R P.2040 (verificato con Sionna RT 2.2).
# 'floorboard' NON va usato: in P.2040 e' definito solo 50-100 GHz e Sionna rifiuta la scena.
# Pavimento -> calcestruzzo = solaio strutturale, cio' che il segnale attraversa tra i piani.
MATERIAL_MAP = {'wall':'itu_concrete','column':'itu_concrete','beam':'itu_concrete',
                'stairs':'itu_concrete','ceiling':'itu_ceiling_board','floor':'itu_concrete',
                'door':'itu_wood','window':'itu_glass','railing':'itu_metal'}
REGION_PRISM = {'h':'corridor','s':'stairs','e':'open','n':'open','w':'open',
                **{c:'room' for c in 'abcdfijklmortuv'},'B':'room','C':'room','D':'room','S':'room'}
SPACING_DEFAULT = {'corridor':0.5,'stairs':0.4,'room':0.9,'open':0.9}

# ------------------------------------------------------------------ caricamento bundle
def _open_member(root, house, suffix):
    """Ritorna i byte del membro <house>*<suffix> da cartella o zip."""
    for p in glob.glob(os.path.join(root,'**',f'{house}*{suffix}'), recursive=True):
        return open(p,'rb').read()
    for zp in glob.glob(os.path.join(root,'**','*.zip'), recursive=True):
        try:
            with zipfile.ZipFile(zp) as z:
                for m in z.namelist():
                    if house in m and m.endswith(suffix):
                        return z.read(m)
        except zipfile.BadZipFile: pass
    raise FileNotFoundError(f'{house}*{suffix} non trovato sotto {root}')

def load_bundle(root, house):
    b = {'house': house}
    txt = _open_member(root, house, '.house').decode(errors='replace')
    b['fsegs'] = json.loads(_open_member(root, house, '.fsegs.json'))
    b['semseg'] = json.loads(_open_member(root, house, '.semseg.json'))
    b['ply_bytes'] = _open_member(root, house, '.ply')
    cmi2mpc, regions, bbox = {}, [], None
    for line in txt.splitlines():
        t = line.split()
        if not t: continue
        if t[0]=='C' and len(t)>=11:
            try: cmi2mpc[int(t[2])] = t[-6].lower()
            except (ValueError,IndexError): pass
        elif t[0]=='R' and len(t)>=16:
            code = t[5]
            regions.append({'idx':int(t[1]),'level':int(t[2]),'code':code,
                            'prism':REGION_PRISM.get(code),
                            'bbox':[float(x) for x in (t[9],t[10],t[11],t[12],t[13],t[14])],
                            'height':float(t[15])})
        elif t[0]=='H' and len(t)>=28:
            try: bbox=[float(x) for x in t[-11:-5]]
            except ValueError: pass
    assert cmi2mpc, 'nessuna riga C nel .house'
    assert regions, 'nessuna riga R nel .house'
    b['cmi2mpc'], b['regions'], b['house_bbox'] = cmi2mpc, regions, bbox
    return b

# ------------------------------------------------------------------ facce -> mpcat40
def face_categories(b):
    seg2cat = {}
    for g in b['semseg']['segGroups']:
        cat = b['cmi2mpc'].get(g.get('label_index'), '(?)')
        for s in g.get('segments', []): seg2cat[s] = cat
    segidx = np.asarray(b['fsegs']['segIndices'])
    # vettorizzato: mappa via array di lookup (i segmenti sono interi non enormi)
    maxseg = int(segidx.max())+1
    lut = np.full(maxseg, -1, dtype=np.int32)
    cats = sorted({c for c in seg2cat.values()})
    cat_id = {c:i for i,c in enumerate(cats)}
    for s,c in seg2cat.items():
        if 0 <= s < maxseg: lut[s] = cat_id[c]
    fc = lut[segidx]              # -1 = senza label
    return fc, cats

# ------------------------------------------------------------------ mesh
def load_mesh(b):
    from plyfile import PlyData
    ply = PlyData.read(io.BytesIO(b['ply_bytes']))
    v = ply['vertex']
    V = np.column_stack([v['x'], v['y'], v['z']]).astype(np.float64)
    fdat = ply['face'].data
    fname = 'vertex_indices' if 'vertex_indices' in fdat.dtype.names else 'vertex_index'
    F = np.vstack(fdat[fname]).astype(np.int64)
    assert F.shape[1]==3, f'facce non triangolari: {F.shape}'
    return V, F

def _submesh(V, F, mask):
    Fs = F[mask]
    used = np.unique(Fs)
    remap = np.full(len(V), -1, dtype=np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[Fs]

def _decimate(V, F, target):
    if len(F) <= target: return V, F
    import fast_simplification
    out_v, out_f = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32),
                                                target_reduction=1.0-target/len(F))
    return np.asarray(out_v, dtype=np.float64), np.asarray(out_f, dtype=np.int64)

def _write_ply(path, V, F):
    from plyfile import PlyData, PlyElement
    ve = np.empty(len(V), dtype=[('x','f4'),('y','f4'),('z','f4')])
    ve['x'],ve['y'],ve['z'] = V[:,0],V[:,1],V[:,2]
    fe = np.empty(len(F), dtype=[('vertex_indices','i4',(3,))])
    fe['vertex_indices'] = F.astype(np.int32)
    PlyData([PlyElement.describe(ve,'vertex'), PlyElement.describe(fe,'face')], text=False).write(path)

# ------------------------------------------------------------------ ancore
def sample_anchors(b, spacing=SPACING_DEFAULT, margin=0.3, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    regs = [r for r in b['regions'] if r['prism']]
    pos, vel, ztype, zinst, level = [], [], [], [], []
    ambiguous = 0
    for r in regs:
        x0,y0,z0,x1,y1,z1 = r['bbox']; cls = r['prism']
        sp = spacing[cls]
        xs = np.arange(x0+margin, x1-margin+1e-9, sp)
        ys = np.arange(y0+margin, y1-margin+1e-9, sp)
        if len(xs)==0 or len(ys)==0: continue
        long_x = (x1-x0) >= (y1-y0)
        axis = np.array([1.,0.,0.]) if long_x else np.array([0.,1.,0.])
        for x in xs:
            for y in ys:
                # ambiguita': il punto cade nel bbox di un'altra regione PRISM dello stesso livello?
                owners = [q for q in regs if q['level']==r['level']
                          and q['bbox'][0]<=x<=q['bbox'][3] and q['bbox'][1]<=y<=q['bbox'][4]]
                if len(owners)>1:
                    best = min(owners, key=lambda q:(q['bbox'][3]-q['bbox'][0])*(q['bbox'][4]-q['bbox'][1]))
                    if best['idx']!=r['idx']: ambiguous += 1; continue
                if cls=='stairs':   # rampa: quota interpolata lungo l'asse lungo (come su Sionna)
                    t = ((x-x0)/max(x1-x0,1e-9)) if long_x else ((y-y0)/max(y1-y0,1e-9))
                    z = z0+0.5 + t*max(z1-z0-0.8, 0.5)
                    s = rng.choice([1.,-1.])
                    v = (axis*0.7*s + np.array([0.,0.,0.5*s]))*rng.uniform(0.9,1.3)
                elif cls=='corridor':
                    z = z0+1.5; v = axis*rng.uniform(1.0,1.6)*rng.choice([1.,-1.])
                elif cls=='open':
                    z = z0+1.5; a = rng.uniform(0,2*np.pi)
                    v = np.array([np.cos(a),np.sin(a),0.])*rng.uniform(0.6,1.2)
                else:
                    z = z0+1.5; v = rng.normal(0,0.15,3); v[2]=0.
                pos.append([x,y,z]); vel.append(v); ztype.append(cls)
                zinst.append(r['idx']); level.append(r['level'])
    assert pos, 'nessuna ancora generata'
    return (np.array(pos), np.array(vel), np.array(ztype), np.array(zinst),
            np.array(level), ambiguous)

def suggest_aps(b, per_level=2):
    """AP ai centroidi delle regioni percorribili piu' grandi di ogni livello, sotto soffitto."""
    aps = []
    by_level = collections.defaultdict(list)
    for r in b['regions']:
        if r['prism'] in ('corridor','open','room'): by_level[r['level']].append(r)
    for lv, rs in sorted(by_level.items()):
        rs = sorted(rs, key=lambda r:-(r['bbox'][3]-r['bbox'][0])*(r['bbox'][4]-r['bbox'][1]))
        pref = [r for r in rs if r['prism'] in ('corridor','open')] or rs
        for r in pref[:per_level]:
            x0,y0,z0,x1,y1,z1 = r['bbox']
            aps.append([(x0+x1)/2, (y0+y1)/2, z0+min(2.6, max(z1-z0-0.3, 2.0))])
    return np.array(aps)

# ------------------------------------------------------------------ scena XML
# colori DISTINTI per materiale: con bsdf identici l'optimizer di Mitsuba (optimize=True,
# default) li deduplica e FONDE tutte le mesh in una sola shape, perdendo l'assegnazione
# dei materiali radio (verificato su Mitsuba 3.9). Colori diversi = bsdf diversi = niente merge.
MATERIAL_COLORS = {'itu_concrete':'0.55 0.55 0.55','itu_ceiling_board':'0.9 0.9 0.85',
                   'itu_floorboard':'0.6 0.45 0.3','itu_wood':'0.5 0.33 0.18',
                   'itu_glass':'0.55 0.75 0.85','itu_metal':'0.7 0.72 0.75'}

def write_scene_xml(path, mesh_files):
    L = ['<scene version="2.1.0">','  <integrator type="path"/>']
    for mat in sorted(set(MATERIAL_MAP.values())):
        rgb = MATERIAL_COLORS.get(mat, '0.5 0.5 0.5')
        L.append(f'  <bsdf type="diffuse" id="{mat}"><rgb name="reflectance" value="{rgb}"/></bsdf>')
    for cat, fn in mesh_files.items():
        L.append(f'  <shape type="ply" id="{cat}">')
        L.append(f'    <string name="filename" value="{fn}"/>')
        L.append(f'    <ref id="{MATERIAL_MAP[cat]}"/>')
        L.append('  </shape>')
    L.append('</scene>')
    open(path,'w').write('\n'.join(L))

# ------------------------------------------------------------------ pipeline completa
def convert(root, house, out_dir, target_faces=250_000, spacing=SPACING_DEFAULT,
            per_level_aps=2, validate=True):
    os.makedirs(os.path.join(out_dir,'mesh'), exist_ok=True)
    print(f'[1/5] bundle {house} ...'); b = load_bundle(root, house)
    print(f'[2/5] mesh ...'); V, F = load_mesh(b)
    fc, cats = face_categories(b)
    assert len(fc)==len(F), f'fsegs {len(fc)} != facce {len(F)}'
    arch_ids = [i for i,c in enumerate(cats) if c in ARCH_MPCAT40]
    n_arch = int(np.isin(fc, arch_ids).sum())
    print(f'    {len(F):,} facce totali | architetturali {n_arch:,} ({n_arch/len(F):.1%})')

    print('[3/5] sottomesh + decimazione per categoria ...')
    budget = {c: max(int(target_faces*np.isin(fc,[cats.index(c)]).sum()/max(n_arch,1)), 2000)
              for c in ARCH_MPCAT40 if c in cats}
    mesh_files, meta_mesh = {}, {}
    for c in sorted(budget):
        m = fc == cats.index(c)
        if m.sum() < 50: continue
        Vs, Fs = _submesh(V, F, m)
        Vd, Fd = _decimate(Vs, Fs, budget[c])
        fn = f'mesh/{c}.ply'; _write_ply(os.path.join(out_dir,fn), Vd, Fd)
        mesh_files[c] = fn
        meta_mesh[c] = {'pre': int(m.sum()), 'post': int(len(Fd))}
        print(f'    {c:<10} {m.sum():>9,} -> {len(Fd):>8,}')
    assert {'wall','floor'} <= set(mesh_files), f'mancano categorie essenziali: {set(mesh_files)}'

    xml = os.path.join(out_dir,'scene.xml'); write_scene_xml(xml, mesh_files)

    print('[4/5] ancore + AP ...')
    pos, vel, ztype, zinst, level, amb = sample_anchors(b, spacing)
    aps = suggest_aps(b, per_level_aps)
    cnt = collections.Counter(ztype.tolist())
    print(f'    ancore: {dict(cnt)} | ambigue scartate: {amb} | AP proposti: {len(aps)}')
    np.savez_compressed(os.path.join(out_dir,'anchors.npz'), pos=pos, vel=vel,
                        ztype=ztype, zinst=zinst, level=level, ap_pos=aps)

    ok_load, n_shapes, scene_bb = None, None, None
    if validate:
        print('[5/5] collaudo Mitsuba ...')
        try:
            import mitsuba as mi
            # variante scalare solo per il collaudo; quella precedente (es. la variante
            # polarizzata impostata da Sionna) viene RIPRISTINATA nel finally sotto,
            # altrimenti un generate() nello stesso processo fallisce (drjit epsilon TypeError)
            _prev_variant = mi.variant(); mi.set_variant('scalar_rgb')
            sc = mi.load_file(xml)          # optimize=True di default: il caso peggiore
            bb = sc.bbox(); scene_bb=[list(bb.min), list(bb.max)]
            # Mitsuba puo' fondere shape che condividono lo STESSO materiale (radio-equivalente,
            # es. wall+stairs entrambe itu_concrete): il collaudo verifica quindi che per ogni
            # MATERIALE il totale di facce caricate coincida con quello scritto.
            exp = {}
            for c in mesh_files: exp[MATERIAL_MAP[c]] = exp.get(MATERIAL_MAP[c],0) + meta_mesh[c]['post']
            got = {}
            for sh_ in sc.shapes(): got[sh_.bsdf().id()] = got.get(sh_.bsdf().id(),0) + sh_.face_count()
            n_shapes = len(sc.shapes()); ok_load = got == exp
            assert ok_load, f'facce per materiale non combaciano:\n  attese {exp}\n  caricate {got}'
            print(f'    OK: {n_shapes} shape, facce per materiale tutte corrette | bbox {np.round(scene_bb,1).tolist()}')
            if b['house_bbox']:
                hb = b['house_bbox']
                print(f'    bbox .house:  [{hb[0]:.1f},{hb[1]:.1f},{hb[2]:.1f}] .. [{hb[3]:.1f},{hb[4]:.1f},{hb[5]:.1f}]')
        except Exception as e:
            ok_load = False; print(f'    !! caricamento fallito: {e}')
        finally:
            try:
                if _prev_variant: mi.set_variant(_prev_variant)
            except NameError: pass

    meta = {'house': house, 'faces_total': int(len(F)), 'faces_arch': n_arch,
            'mesh': meta_mesh, 'anchors': dict(cnt), 'ambiguous_skipped': amb,
            'n_aps': int(len(aps)), 'mitsuba_ok': ok_load, 'n_shapes': n_shapes,
            'scene_bbox': scene_bb, 'material_map': MATERIAL_MAP,
            'spacing': spacing, 'target_faces': target_faces}
    json.dump(meta, open(os.path.join(out_dir,'meta.json'),'w'), indent=1)
    print(f'\nscena pronta in {out_dir}/ (scene.xml + mesh/ + anchors.npz + meta.json)')
    return meta

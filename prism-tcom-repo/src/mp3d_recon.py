"""
mp3d_recon.py — RICOGNIZIONE Matterport3D per PRISM (da lanciare appena arriva l'accesso).

Scopo: PRIMA di scrivere il convertitore scena, misurare se MP3D sostiene il task:
  GATE 1  copertura di classi : quanti edifici hanno TUTTE le classi PRISM
          (corridor / room / open / stairs) popolate?
  GATE 2  massa per classe    : regioni totali e area [m^2] per classe — bastano
          per generare ancore bilanciate?
  GATE 3  mesh trattabili     : vertici/facce dal solo header .ply (non carica la
          mesh) — la decimazione e il ray tracing sono alla nostra portata?
  GATE 4  (opzionale, 1 casa) frazione architetturale: % di facce wall/floor/
          ceiling/door/window da fsegs.json+semseg.json — quanto si butta
          scartando l'arredo?
Esito: classifica degli edifici candidati + proposta del PILOTA + report JSON.

Fonte del formato: data_organization.md del repo niessner/Matterport (riga R:
  R region_index level_index 0 0 label px py pz xlo ylo zlo xhi yhi zhi height 0 0 0 0
label = codice a 1 lettera, es. h=hallway, s=stairs, e=entryway/lobby, n=lounge).
NON ancora testato sui dati reali: parser difensivo, warning per riga, mai crash
su un file storto. Testato su fixture sintetico conforme alla specifica.

USO (Colab, dopo il download anche PARZIALE — bastano le house_segmentations):
  python download_mp.py -o /content/mp3d --type house_segmentations   # (script loro)
  # poi:
  from mp3d_recon import run_recon
  rep = run_recon('/content/mp3d')                      # cerca .house ovunque, anche negli zip
  rep = run_recon('/content/mp3d', deep_dive='17DRP5sb8fy')   # + GATE 4 su una casa
"""
import os, io, json, glob, zipfile, collections

# ---------------------------------------------------------------- tassonomia
REGION_LABELS = {  # tabella documentata dei codici regione
 'a':'bathroom','b':'bedroom','c':'closet','d':'dining room','e':'entryway/lobby',
 'f':'family room','g':'garage','h':'hallway','i':'library','j':'laundry','k':'kitchen',
 'l':'living room','m':'meeting room','n':'lounge','o':'office','p':'porch/deck (out)',
 'r':'rec/game room','s':'stairs','t':'toilet','u':'utility','v':'tv room','w':'gym',
 'x':'outdoor','y':'balcony','z':'other','B':'bar','C':'classroom','D':'dining booth',
 'S':'spa/sauna','Z':'junk','-':'none'}

# mappa MP3D -> classi PRISM (MODIFICABILE: ogni scelta e' dichiarata, da riportare nel paper)
PRISM_MAP = {
 'corridor': ['h'],
 'stairs'  : ['s'],
 'open'    : ['e','n','w'],          # lobby/foyer, lounge, palestra: spazi aperti percorribili
 'room'    : ['a','b','c','d','f','i','j','k','l','m','o','r','t','u','v','B','C','D','S'],
}
EXCLUDED = ['p','x','y','g','z','Z','-']   # outdoor, garage, junk, senza label
_L2P = {c: cls for cls, codes in PRISM_MAP.items() for c in codes}

# label architetturali per il GATE 4. Nel rilascio REALE i segGroups non hanno il campo
# 'label' testuale documentato ma 'label_index' = category_mapping_index delle righe C del
# .house (verificato su 1LXtFkjw3qL: 549/550); da li' si risale al nome mpcat40.
# Il percorso 'label' testuale resta come fallback per eventuali varianti.
ARCH_LABELS = {'wall','floor','ceiling','door','window','column','beam','railing',
               'stairs','steps','floor mat'}
ARCH_MPCAT40 = {'wall','floor','ceiling','door','window','column','beam','railing','stairs'}

# ---------------------------------------------------------------- parser .house
def parse_house(text, name='?'):
    """Ritorna dict con header, lista regioni e conteggi. Difensivo: una riga storta
    produce un warning, non un crash."""
    out = {'name': name, 'regions': [], 'levels': 0, 'warn': []}
    for ln, line in enumerate(text.splitlines(), 1):
        t = line.split()
        if not t: continue
        try:
            if t[0] == 'H' and len(t) >= 13:
                # header: H name label #img #pano #vert #surf #seg #obj #cat #regions #portals #levels ...
                out['declared_regions'] = int(t[10]); out['levels'] = int(t[12])
            elif t[0] == 'L':
                out['levels'] = max(out['levels'], int(t[1]) + 1)
            elif t[0] == 'R' and len(t) >= 16:
                lab = t[5]
                xlo, ylo = float(t[9]), float(t[10]); xhi, yhi = float(t[12]), float(t[13])
                out['regions'].append({
                    'idx': int(t[1]), 'level': int(t[2]), 'code': lab,
                    'label': REGION_LABELS.get(lab, f'?{lab}'),
                    'prism': _L2P.get(lab),            # None = esclusa
                    'area': max(0.0, (xhi - xlo) * (yhi - ylo)),
                    'height': float(t[15]),
                    'bbox': [xlo, ylo, float(t[11]), xhi, yhi, float(t[14])]})
            elif t[0] == 'R':
                out['warn'].append(f'{name}:{ln}: riga R troncata ({len(t)} campi), regione persa')
        except (ValueError, IndexError) as e:
            out['warn'].append(f'{name}:{ln}: {e}')
    return out

def _ply_header_counts(fh):
    """Vertici/facce dal solo header ASCII di un .ply (anche binario). Niente load."""
    v = f = None
    for _ in range(200):
        line = fh.readline()
        if not line: break
        s = line.decode('ascii', 'replace').strip() if isinstance(line, bytes) else line.strip()
        if s.startswith('element vertex'): v = int(s.split()[-1])
        elif s.startswith('element face'): f = int(s.split()[-1])
        elif s == 'end_header': break
    return v, f

# ---------------------------------------------------------------- raccolta file
def _find_houses(root):
    """Trova i .house sotto root, anche dentro gli zip (download_mp lascia zip per tipo).
    Ritorna lista di (nome_casa, testo_house, percorso_ply_o_None, zip_sorgente_o_None)."""
    found = {}
    for p in glob.glob(os.path.join(root, '**', '*.house'), recursive=True):
        name = os.path.splitext(os.path.basename(p))[0]
        ply = os.path.join(os.path.dirname(p), name + '.ply')
        found[name] = (open(p, errors='replace').read(), ply if os.path.exists(ply) else None, None)
    for zp in glob.glob(os.path.join(root, '**', '*.zip'), recursive=True):
        try:
            with zipfile.ZipFile(zp) as z:
                for m in z.namelist():
                    if m.endswith('.house'):
                        name = os.path.splitext(os.path.basename(m))[0]
                        if name in found: continue
                        ply_m = next((x for x in z.namelist() if x.endswith(name + '.ply')), None)
                        found[name] = (z.read(m).decode(errors='replace'), ply_m, zp)
        except zipfile.BadZipFile:
            print(f'  !! zip corrotto, salto: {zp}')
    return found

# ---------------------------------------------------------------- GATE 4
def deep_dive_arch_fraction(root, house):
    """% facce architetturali. Percorso principale (rilascio reale): semseg.label_index ->
    righe C del .house -> nome mpcat40. Fallback: campo 'label' testuale documentato.
    Nessun caricamento mesh: solo JSON + .house."""
    def _load_json(nm):
        for p in glob.glob(os.path.join(root, '**', f'{house}*{nm}'), recursive=True):
            return json.load(open(p))
        for zp in glob.glob(os.path.join(root, '**', '*.zip'), recursive=True):
            try:
                with zipfile.ZipFile(zp) as z:
                    for m in z.namelist():
                        if house in m and m.endswith(nm):
                            return json.loads(z.read(m))
            except zipfile.BadZipFile: pass
        return None
    def _load_house_text():
        for p in glob.glob(os.path.join(root, '**', f'{house}.house'), recursive=True):
            return open(p, errors='replace').read()
        for zp in glob.glob(os.path.join(root, '**', '*.zip'), recursive=True):
            try:
                with zipfile.ZipFile(zp) as z:
                    for m in z.namelist():
                        if m.endswith(f'{house}.house'):
                            return z.read(m).decode(errors='replace')
            except zipfile.BadZipFile: pass
        return None
    fsegs, semseg = _load_json('.fsegs.json'), _load_json('.semseg.json')
    if not fsegs or not semseg:
        print(f'  [GATE4] fsegs/semseg non trovati per {house} - salto'); return None

    # mappa segmento -> label: prima il percorso reale (label_index + C lines), poi il fallback
    seg2lab, mode = {}, None
    groups = semseg.get('segGroups', [])
    if groups and 'label_index' in groups[0]:
        txt = _load_house_text()
        cmi2mpc = {}
        if txt:
            for line in txt.splitlines():
                t = line.split()
                if t and t[0] == 'C' and len(t) >= 11:
                    try: cmi2mpc[int(t[2])] = t[-6].lower()   # mpcat40_name, davanti ai 5 zeri finali
                    except (ValueError, IndexError): pass
        for g in groups:
            lab = cmi2mpc.get(g.get('label_index'), '(?)')
            for sg in g.get('segments', []): seg2lab[sg] = lab
        mode, arch_set = 'label_index->C->mpcat40', ARCH_MPCAT40
    else:
        for g in groups:
            lab = str(g.get('label', '')).strip().lower()
            for sg in g.get('segments', []): seg2lab[sg] = lab
        mode, arch_set = "campo 'label' testuale", ARCH_LABELS

    idx = fsegs.get('segIndices', [])
    n = len(idx); arch = sum(1 for sg in idx if seg2lab.get(sg) in arch_set)
    unl = sum(1 for sg in idx if sg not in seg2lab)
    lab_hist = collections.Counter(seg2lab.get(sg, '(unlabeled)') for sg in idx)
    print(f'\n[GATE 4] {house} (via {mode}): {n:,} facce | architetturali {arch/max(n,1):.1%} | senza label {unl/max(n,1):.1%}')
    print('  top label per n. facce:', lab_hist.most_common(12))
    return {'faces': n, 'arch_frac': arch / max(n, 1), 'unlabeled_frac': unl / max(n, 1), 'mode': mode}

# ---------------------------------------------------------------- ricognizione
def run_recon(root, deep_dive=None, min_rooms=2, out_json='mp3d_recon_report.json'):
    houses = _find_houses(root)
    assert houses, f'nessun .house trovato sotto {root} — scarica --type house_segmentations'
    print(f'[recon] {len(houses)} edifici trovati sotto {root}\n')

    rows, global_hist = [], collections.Counter()
    for name, (text, ply, zp) in sorted(houses.items()):
        h = parse_house(text, name)
        cls = collections.Counter(r['prism'] for r in h['regions'] if r['prism'])
        area = collections.defaultdict(float)
        for r in h['regions']:
            if r['prism']: area[r['prism']] += r['area']
        for r in h['regions']: global_hist[r['code']] += 1
        decl = h.get('declared_regions')
        if decl is not None and decl != len(h['regions']):
            h['warn'].append(f'header dichiara {decl} regioni, lette {len(h["regions"])}')
        nv = nf = None
        if ply:
            try:
                if zp:
                    with zipfile.ZipFile(zp) as z, z.open(ply) as fh: nv, nf = _ply_header_counts(fh)
                else:
                    with open(ply, 'rb') as fh: nv, nf = _ply_header_counts(fh)
            except Exception as e:
                h['warn'].append(f'ply header: {e}')
        complete = (cls.get('corridor', 0) >= 1 and cls.get('stairs', 0) >= 1 and
                    cls.get('open', 0) >= 1 and cls.get('room', 0) >= min_rooms)
        rows.append({'house': name, 'levels': h['levels'], 'n_regions': len(h['regions']),
                     'counts': dict(cls), 'area_m2': {k: round(v, 1) for k, v in area.items()},
                     'mesh_vertices': nv, 'mesh_faces': nf, 'complete': complete,
                     'warnings': h['warn']})

    # ---- stampa
    print(f"{'house':<14}{'lv':>3}{'corr':>5}{'room':>5}{'open':>5}{'stair':>6}{'facce mesh':>12}  verdetto")
    for r in sorted(rows, key=lambda r: (not r['complete'], -sum(r['counts'].values()))):
        c = r['counts']; mf = f"{r['mesh_faces']:,}" if r['mesh_faces'] else '—'
        print(f"{r['house']:<14}{r['levels']:>3}{c.get('corridor',0):>5}{c.get('room',0):>5}"
              f"{c.get('open',0):>5}{c.get('stairs',0):>6}{mf:>12}  {'OK 4 classi' if r['complete'] else '--'}")
        for w in r['warnings'][:3]: print(f'    !! {w}')

    ok = [r for r in rows if r['complete']]
    tot = collections.Counter()
    for r in rows:
        for k, v in r['counts'].items(): tot[k] += v
    print(f'\n[GATE 1] edifici con tutte e 4 le classi: {len(ok)}/{len(rows)}'
          f'  (soglia pilota: >=1, soglia scala: >=10)')
    print(f'[GATE 2] regioni totali per classe: {dict(tot)}')
    faces = [r['mesh_faces'] for r in rows if r['mesh_faces']]
    if faces:
        faces.sort()
        print(f'[GATE 3] facce mesh: min {faces[0]:,} | mediana {faces[len(faces)//2]:,} | max {faces[-1]:,}'
              f'  (>5M = decimazione aggressiva necessaria)')
    else:
        print('[GATE 3] nessun .ply raggiungibile — rilancia dopo il download delle house_segmentations')
    print('\nIstogramma codici regione (tutti gli edifici):')
    for code, n in global_hist.most_common():
        print(f"  {code}  {REGION_LABELS.get(code, '?'):<22} {n:>4}  -> {_L2P.get(code, 'ESCLUSA')}")

    pilot = None
    if ok:
        # pilota: edificio completo, piu' bilanciato (max del minimo tra le classi), mesh non estrema
        pilot = max(ok, key=lambda r: (min(r['counts'].get(k, 0) for k in PRISM_MAP),
                                       -(r['mesh_faces'] or 10**9)))['house']
        print(f'\n>>> PILOTA PROPOSTO: {pilot}')
    else:
        print('\n>>> NESSUN edificio con 4 classi: valutare task a 3 classi (senza stairs) '
              'o allargare PRISM_MAP — NON forzare, discuterne prima.')

    rep = {'root': root, 'n_houses': len(rows), 'n_complete': len(ok),
           'totals': dict(tot), 'pilot': pilot, 'houses': rows}
    if deep_dive: rep['deep_dive'] = {deep_dive: deep_dive_arch_fraction(root, deep_dive)}
    if out_json:
        json.dump(rep, open(out_json, 'w'), indent=1)
        print(f'\nreport salvato: {out_json}')
    return rep

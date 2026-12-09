import numpy as np

C0 = 299792458.0


# =====================================================================
#  FLOORPLAN: tipi ripetuti (2 corridoi lontani+ortogonali, 2 stanze,
#  open space, scala aperta) per il test "tipo non posizione".
# =====================================================================
def floorplan():
    zones = [
        ('corridor', 0, [2, 14, 3, 5],   np.array([1., 0., 0.])),
        ('corridor', 1, [25, 27, 6, 16], np.array([0., 1., 0.])),
        ('room',     2, [2, 8, 12, 18],  None),
        ('room',     3, [22, 28, 2, 8],  None),
        ('open',     4, [10, 22, 8, 16], None),
        ('stairs',   5, [14, 18, 13, 17], np.array([0., 1., 0.])),  # rampa: avanza in y, sale in z
    ]
    walls = []
    h, th = 3.0, 0.2

    def wall(x0, x1, y0, y1, z0=0.0, z1=h):
        cx, cy, cz = (x0+x1)/2, (y0+y1)/2, (z0+z1)/2
        sx, sy, sz = max(x1-x0, th), max(y1-y0, th), max(z1-z0, th)
        walls.append((cx, cy, cz, sx/2, sy/2, sz/2, 'itu_concrete'))

    wall(0, 30, 0, th); wall(0, 30, 20-th, 20); wall(0, th, 0, 20); wall(30-th, 30, 0, 20)  # perimetro
    wall(2, 9, 3-th, 3); wall(11, 14, 3-th, 3); wall(2, 14, 5, 5+th)                          # corridoio A
    wall(27, 27+th, 6, 16); wall(25-th, 25, 6, 9); wall(25-th, 25, 13, 16)                    # corridoio B
    wall(2, 5, 12-th, 12); wall(7, 8, 12-th, 12); wall(2, 8, 18, 18+th)                       # stanza A
    wall(2-th, 2, 12, 18); wall(8, 8+th, 12, 18)
    wall(22, 25, 2-th, 2); wall(27, 28, 2-th, 2); wall(22, 28, 8, 8+th)                       # stanza B
    wall(22-th, 22, 2, 8); wall(28, 28+th, 2, 8)
    wall(14-th, 14, 13, 17)                                                                   # scala (1 sola parete: aperta)
    return zones, walls


def zone_velocity(ztype, axis, rng):
    if ztype == 'corridor':
        return axis * rng.uniform(1.0, 1.6) * rng.choice([1., -1.])      # diretto, veloce
    if ztype == 'room':
        v = rng.normal(0, 0.15, 3); v[2] = 0; return v                    # quasi fermo
    if ztype == 'open':
        a = rng.uniform(0, 2*np.pi); return np.array([np.cos(a), np.sin(a), 0]) * rng.uniform(0.6, 1.2)
    if ztype == 'stairs':
        s = rng.choice([1., -1.]); return np.array([0., 0.7*s, 0.5*s]) * rng.uniform(0.9, 1.3)  # y + z
    return np.zeros(3)


def zone_anchors(zones, seed=0):
    rng = np.random.default_rng(seed)
    pts, typ, inst, vel = [], [], [], []
    for ztype, zid, bb, axis in zones:
        sp = 0.4 if ztype in ('stairs', 'corridor') else 0.9   # piu' fitto dove la copertura e' fragile
        for x in np.arange(bb[0]+0.3, bb[1]-0.1, sp):
            for y in np.arange(bb[2]+0.3, bb[3]-0.1, sp):
                z = (0.5 + 2.2*(y-bb[2])/(bb[3]-bb[2])) if ztype == 'stairs' else 1.5
                pts.append([x, y, z]); typ.append(ztype); inst.append(zid)
                vel.append(zone_velocity(ztype, axis, rng))
    return np.array(pts), np.array(typ), np.array(inst), np.array(vel)


def write_scene_xml(path='scene.xml'):
    zones, walls = floorplan()
    L = ['<scene version="2.1.0">', '  <integrator type="path"/>',
         '  <bsdf type="diffuse" id="itu_concrete"><rgb name="reflectance" value="0.5"/></bsdf>',
         '  <shape type="rectangle" id="ground">',
         '    <transform name="to_world"><scale x="20" y="20" z="1"/><translate x="15" y="10" z="0"/></transform>',
         '    <ref id="itu_concrete"/></shape>']
    for i, (cx, cy, cz, hx, hy, hz, mat) in enumerate(walls):
        L += [f'  <shape type="cube" id="wall_{i}">',
              f'    <transform name="to_world"><scale x="{hx:.3f}" y="{hy:.3f}" z="{hz:.3f}"/>'
              f'<translate x="{cx:.3f}" y="{cy:.3f}" z="{cz:.3f}"/></transform>',
              f'    <ref id="{mat}"/></shape>']
    L.append('</scene>')
    open(path, 'w').write('\n'.join(L))
    return path, zones


# =====================================================================
#  Sintesi CSI(t) via Doppler dai path (validata offline).
# =====================================================================
def synth_csi_window(a, tau, dep_dirs, v, fc=3.5e9, df=120e3, n_sub=32, W=32, Fs=None):
    lam = C0 / fc
    if Fs is None:
        Fs = max(200.0, 4.0 * np.linalg.norm(v) / lam)
    M, P = a.shape
    fk = fc + (np.arange(n_sub) - n_sub/2) * df
    fD = (dep_dirs @ v) / lam
    t = np.arange(W) / Fs
    delay = np.exp(-2j*np.pi*np.outer(fk, tau))
    H = np.zeros((W, M, n_sub), complex)
    for w in range(W):
        H[w] = ((a * np.exp(2j*np.pi*fD*t[w])[None, :]) @ delay.T)
    return H.reshape(W, M*n_sub)


def mock_paths(ztype, M=8, P=None, seed=0):
    rng = np.random.default_rng(seed)
    P = P or {'corridor': 4, 'open': 2, 'room': 10, 'stairs': 6}[ztype]
    los = {'corridor': 2.0, 'open': 2.8, 'room': 0.4, 'stairs': 0.7}[ztype]
    dep = rng.normal(0, 1, (P, 3)); dep /= (np.linalg.norm(dep, axis=1, keepdims=True)+1e-9)
    a = (rng.normal(0, 0.4, (M, P)) + 1j*rng.normal(0, 0.4, (M, P)))
    steer = np.exp(1j*np.arange(M)[:, None]*np.pi*np.sin(np.arctan2(dep[:, 1], dep[:, 0]))[None, :])
    a = a * steer
    a[:, 0] *= los / (np.abs(a[:, 0]).mean()+1e-9)
    tau = np.sort(rng.uniform(0, 200e-9, P)); tau[0] = 0
    return a, tau, dep

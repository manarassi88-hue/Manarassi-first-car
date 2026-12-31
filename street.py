"""Arabian Gulf Street, Kuwait: displaced asphalt, standing water, gutters, date palms, sodium lamps, the bay and Kuwait Towers."""
import bpy, os, math, cv2, numpy as np
from mathutils import Vector, Matrix
from scipy.ndimage import gaussian_filter
from bl import *
from mats import *
import geo, motion as mo

WARM, COOL = mo.WARM, mo.COOL
DISP = .075                 # metres per unit of the scanned height map
LIVE = {}                   # things set_time() touches


def link(o, c=None):
    (c or bpy.context.scene.collection).objects.link(o); return o


def coll(name, on=False):
    c = bpy.data.collections.new(name)
    if on:
        bpy.context.scene.collection.children.link(c)
    return c


def inst(c, loc, rz=0., s=1.):
    o = bpy.data.objects.new('i_' + c.name, None); o.instance_type = 'COLLECTION'; o.instance_collection = c
    o.location = loc; o.rotation_euler = (0, 0, rz); o.scale = (s, s, s) if np.isscalar(s) else s
    return link(o)


def cyl(p0, p1, r0, r1=None, n=16):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = geo.tube(np.stack([p0, p0 * .5 + p1 * .5, p1]), [0, .3, 1] if abs((p1 - p0)[2]) < 1e-3 else [1, 0, 0], r0, r0, n=n)
    if r1 is not None:
        t = np.clip(((m.V - p0) @ (p1 - p0)) / ((p1 - p0) @ (p1 - p0)), 0, 1)[:, None]; ax = p0 + t * (p1 - p0)
        m.V = ax + (m.V - ax) * (1 + t * (r1 / r0 - 1))
    return m


def quad(name, c, ux, uy, mat, collc=None, uv=(0, 0, 1, 1)):
    c, ux, uy = (np.asarray(a, float) for a in (c, ux, uy)); nn = np.cross(ux, uy); nn = nn / np.linalg.norm(nn); a, b, e, f = uv
    return mesh_obj(name, geo.M(np.array([c - ux - uy, c + ux - uy, c + ux + uy, c - ux + uy]), [[0, 1, 2], [0, 2, 3]], {'n': np.tile(nn, (4, 1))}), mat, collc, uv=np.array([[a, b], [e, b], [e, f], [a, f]], float))


def heightfield(name, X, Y, Z, mat, c=None):
    ny, nx = Z.shape; dx, dy = X[1] - X[0], Y[1] - Y[0]
    gx, gy = np.gradient(Z, dx, axis=1), np.gradient(Z, dy, axis=0)
    n = np.stack([-gx, -gy, np.ones_like(Z)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    xx, yy = np.meshgrid(X, Y); i = np.arange(ny * nx).reshape(ny, nx); a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, e], 1)])
    return mesh_obj(name, geo.M(np.stack([xx, yy, Z], -1).reshape(-1, 3), F, {'n': n.reshape(-1, 3)}), mat, c)


# ---------------------------------------------------------------- road surface
def scan_height(n):
    h = cv2.imread(f'{HERE}/tex/scan/asphalt_pit_lane_Displacement.png', -1).astype(np.float32) / 65535
    h = cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA)[::-1]
    return (h - h.mean()) * DISP


def fractal(shape, cells, seed, octaves=4, gain=.55):
    r = np.random.default_rng(seed); o = np.zeros(shape, np.float32); a = 1.
    for k in range(octaves):
        g = r.standard_normal((max(2, int(cells[0] * 2**k)) + 3, max(2, int(cells[1] * 2**k)) + 3)).astype(np.float32)
        o += a * cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC); a *= gain
    return o / o.std()


def water_level(X, Y, kerbs, lanes, seed):
    """Depth of the water surface against the mean asphalt level, in metres: mostly a film, pools in ruts and gutters."""
    L = fractal((len(Y), len(X)), ((Y[-1] - Y[0]) / 2.6, (X[-1] - X[0]) / 6.5), seed, 5, .58) * .00120 + .00045
    for c in lanes:
        for o in (-.78, .78):
            L += .00095 * np.exp(-((Y - c - o) / .27)**2)[:, None]
    for k in kerbs:
        L += .0085 * np.exp(-np.abs(Y - k) / .20)[:, None] - .0004
    return L


def build_road(near):
    """near: x range that gets real displacement; the rest is the same material on flat ground."""
    a_near, a_far = asphalt_material(True), asphalt_material(False)
    n = 1000; h = scan_height(n); g = np.arange(n + 1) / n * ROAD_TILE; H = np.pad(h, ((0, 1), (0, 1)), mode='wrap')
    # normals wrap across the tile border
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * ROAD_TILE / n); gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * ROAD_TILE / n)
    c = coll('tile'); o = heightfield('tile_', g, g, H, a_near, c)
    nn = np.stack([-np.pad(gx, ((0, 1), (0, 1)), mode='wrap'), -np.pad(gy, ((0, 1), (0, 1)), mode='wrap'), np.ones((n + 1, n + 1))], -1).reshape(-1, 3); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    o.data.normals_split_custom_set_from_vertices(nn.astype(np.float32))
    x0, x1 = 2. * math.floor(near[0] / 2), 2. * math.ceil(near[1] / 2)
    for x in np.arange(x0, x1, 2.):
        for y in (-6., -4., -2., 0., 2., 4., 8., 10., 12., 14., 16., 18., 20.):
            inst(c, (x, y, 0))
    for a, b in ((-400., x0), (x1, 1500.)):
        for y0, y1 in ((-5.62, 5.62), (9.74, 21.06)):
            quad('road_far', [(a + b) / 2, (y0 + y1) / 2, 0], [(b - a) / 2, 0, 0], [0, (y1 - y0) / 2, 0], a_far)
    w = water_material()
    d = .05; X = np.arange(x0 - 2, x1 + 2 + d, d)
    Y = np.arange(-5.62, 5.62 + d, d); Z = water_level(X, Y, (-5.55, 5.55), (-3.45, 0., 3.45), 5)
    LIVE['water'] = (heightfield('water1', X, Y, Z, w), X, Y, Z)
    Y = np.arange(9.74, 21.06 + d, d); heightfield('water2', X, Y, water_level(X, Y, (9.8, 21.), (12., 15.4, 19.), 9), w)
    for a, b in ((-400., x0 - 2), (x1 + 2, 1500.)):
        d2 = .4; X = np.arange(a, b + d2, d2)
        for y0, y1, k, l, s in ((-5.62, 5.62, (-5.55, 5.55), (-3.45, 0., 3.45), 15), (9.74, 21.06, (9.8, 21.), (12., 15.4, 19.), 19)):
            Y = np.arange(y0, y1 + .1, .1); heightfield('water_far', X, Y, water_level(X, Y, k, l, s) + .0006, w)


def tracks(x_car):
    """The tyres press the film aside; it closes again over a couple of seconds."""
    o, X, Y, Z = LIVE['water']; import car
    D = np.zeros_like(Z)
    for xc, yc, hw in ((car.XF, car.YF, .118), (car.XR, car.YR, .128)):
        u = (x_car + xc) - X; k = np.where(u > -.03, np.exp(-np.clip(u, 0, None) / 11.), 0.)[None]
        for s in (-1, 1):
            q = np.abs(Y - s * yc)[:, None]
            D += k * (-.0026 * (q < hw) + .0016 * np.exp(-((q - hw - .05) / .038)**2))
    co = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', co); co[2::3] = (Z + D).ravel(); o.data.vertices.foreach_set('co', co); o.data.update()


# ---------------------------------------------------------------- date palms
def palm(seed, c, mats, fairy):
    rng = np.random.default_rng(seed * 17 + 3)
    H = rng.uniform(5.2, 8.4); nz = 260; z = np.linspace(0, H, nz)
    amp, ph = rng.uniform(.10, .55), rng.uniform(0, 6.28); s_ = z / H
    path = np.stack([amp * np.cos(ph) * s_**1.7 + .07 * np.sin(s_ * rng.uniform(3, 6)), amp * np.sin(ph) * s_**1.7 + .06 * np.sin(s_ * rng.uniform(3, 6) + 1), z], 1)
    r = .185 * (1 - .16 * s_) + .10 * np.exp(-z / .30) + .05 * np.exp(-(H - z) / .5)
    na = 56; th = np.arange(na + 1) / na * 2 * np.pi
    ring = z[:, None] / .115; col = th[None] / (2 * np.pi) * 11                    # cut leaf bases in a spiral lattice
    u = (col + ring * .5) % 1 - .5; v = (ring + 0 * col) % 1
    scale = .030 * (1 - v)**.6 * np.clip(1 - (np.abs(u) * 2)**3, 0, 1) * (1 + .3 * np.sin(col * 9.1 + ring * 3.3))
    R = r[:, None] + scale * np.linspace(.55, 1.25, nz)[:, None]
    G = path[:, None] + np.stack([R * np.cos(th), R * np.sin(th), np.zeros_like(R)], -1)
    mesh_obj(f'trunk{seed}', geo.grid(G), mats['trunk'], c)
    top = path[-1]; V, F, Nn, Q = [], [], [], []; nf = int(rng.integers(38, 58)); stems = []; drop = rng.uniform(95, 125); dens = rng.uniform(.75, 1.1)
    for i in range(nf):
        az = i * 2.39996 + rng.uniform(-.16, .16); el = np.deg2rad(82 - drop * (i / nf)**rng.uniform(.8, 1.05) + rng.uniform(-9, 9)); L = rng.uniform(2.2, 3.3)
        n = 46; s = np.linspace(0, 1, n); ang = el - rng.uniform(.9, 1.5) * s**1.5; ds = L / (n - 1); tw = rng.uniform(-.5, .5)
        rr = np.cumsum(np.cos(ang)) * ds; zz = np.cumsum(np.sin(ang)) * ds; az_ = az + rng.uniform(-.12, .12) * s
        p = top + np.stack([rr * np.cos(az_), rr * np.sin(az_), zz + .05], 1)
        tg = np.gradient(p, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); sd = np.array([-np.sin(az), np.cos(az), 0.]); up = np.cross(tg, sd); up *= np.sign(up[:, 2:3] + 1e-9)
        stems.append((p, up)); dead = i > nf * .88
        for j in range(5, n):
            for sg in (-1, 1):
                if rng.random() > dens: continue
                w = .50 * np.sin(np.pi * (.10 + .86 * s[j]))**.7 * rng.uniform(.8, 1.12); c_, s__ = math.cos(tw * s[j]), math.sin(tw * s[j])
                d = (sd * c_ + up[j] * s__) * sg * .74 + tg[j] * rng.uniform(.5, .75) + up[j] * rng.uniform(.0, .38) + rng.normal(0, .07, 3); d /= np.linalg.norm(d)
                q = p[j]; b = len(V); hw = np.cross(d, up[j]); hw = hw / np.linalg.norm(hw) * .0135; g = np.array([0, 0, -1.])
                V += [q - hw * .5, q + hw * .5, q + d * w * .45 + hw + g * .02 * w, q + d * w * .45 - hw + g * .02 * w, q + d * w + g * (.16 * w + (.2 * w if dead else 0))]
                nn = np.cross(hw, d); nn = nn / np.linalg.norm(nn); nn *= np.sign(nn[2] + 1e-9); Nn += [nn] * 5; F += [[b, b + 1, b + 2], [b, b + 2, b + 3], [b + 3, b + 2, b + 4]]; Q += [s[j]] * 4 + [min(1.3, s[j] + .2)]
    V = np.array(V); o = mesh_obj(f'fronds{seed}', geo.M(V, np.array(F), {'n': np.array(Nn)}), mats['frond'], c)
    LIVE.setdefault('fronds', []).append((o, V.astype(np.float32), np.array(Q, np.float32), np.arctan2(V[:, 1] - top[1], V[:, 0] - top[0]).astype(np.float32), seed))
    mesh_obj(f'stems{seed}', geo.join([geo.tube(p[::3], u[::3], .017, .011, n=6, taper=True) for p, u in stems]), mats['stem'], c)
    if fairy:
        t = np.linspace(0, 2 * np.pi * H * 2.1, int(H * 26)); zf = np.linspace(.3, H - .5, len(t)); rf = np.interp(zf, z, r) + .045
        a = np.stack([np.interp(zf, z, path[:, 0]) + rf * np.cos(t), np.interp(zf, z, path[:, 1]) + rf * np.sin(t), zf + rng.normal(0, .012, len(t))], 1)
        mesh_obj(f'fairy{seed}', geo.join([geo.superellipsoid(q, [.011] * 3, 1, 1, 6, 8) for q in a]), mats['fairy'], c)


def sway(t):
    """Wind off the bay: slow gusts plus flutter growing towards the frond tips."""
    for o, V, q, az, k in LIVE.get('fronds', ()):
        gust = .6 + .4 * math.sin(.9 * t + k) + .25 * math.sin(2.3 * t + 2 * k)
        a = q**1.6; W = V.copy()
        W[:, 1] += a * (.30 * gust + .10 * np.sin(5.1 * t + 3 * az + k)); W[:, 0] += a * (.10 * np.sin(3.7 * t + 2 * az)); W[:, 2] += a * (.09 * np.sin(6.3 * t + 5 * az + k) - .06 * gust)
        o.data.vertices.foreach_set('co', W.ravel()); o.data.update()


# ---------------------------------------------------------------- lamps
def ies_file():
    """Type C cobra-head street optic: batwing along the road, cut off above 80 degrees."""
    v = np.r_[np.arange(0, 91, 5.)]; h = np.arange(0, 91, 15.); rows = []
    for ph in h:
        along = math.cos(math.radians(ph))**2
        pk = 40 + 24 * along
        I = 230 * (.62 + (.75 + .9 * along) * np.exp(-((v - pk) / 17.)**2)) * np.clip((86 - v) / 12., 0, 1) * np.where(v < pk, 1, 1)
        rows.append(I)
    f = f'{HERE}/tex/street.ies'
    j = lambda a: '\n'.join(' '.join(f'{x:.1f}' for x in a[i:i + 10]) for i in range(0, len(a), 10))
    open(f, 'w').write('IESNA:LM-63-2002\n[TEST] written in code\n[MANUFAC] none\nTILT=NONE\n' + f'1 1000 1.0 {len(v)} {len(h)} 1 2 .5 .2 .0\n1.0 1.0 150\n{j(v)}\n{j(h)}\n' + '\n'.join(j(r) for r in rows) + '\n')
    return f


def light(name, kind, loc, e, col, parent=None, c=None, look=None, **kw):
    l = bpy.data.lights.new(name, kind); l.energy = e; l.color = col
    for k, v in kw.items():
        setattr(l, k, v)
    o = bpy.data.objects.new(name, l); o.location = loc
    if look is not None:
        o.rotation_euler = Vector(look).to_track_quat('-Z', 'Y').to_euler()
    link(o, c); o.parent = parent
    return o


def build_lamps(x_near):
    pole = principled('pole', (.055, .057, .060), .38, .7)
    H, A = mo.LAMP_H, mo.LAMP_ARM; ies = ies_file()
    # lantern bowl: bright refractor with a hot core, so it reads as a lamp and not a white card
    n = N('bowl'); co = objco(n); x, y, z = xyz(n, co)
    hot = n.math('ADD', n.math('MULTIPLY', n.ramp(n.math('ABSOLUTE', x), .13, .0), 1.), .08)
    bowl = n.surf(n.node('Emission', Color=WARM, Strength=n.math('MULTIPLY', hot, 700.))); bowl.cycles.emission_sampling = 'NONE'
    c = coll('lamp')
    mesh_obj('lp', cyl([0, 0, 0], [0, 0, H - .3], .11, .06), pole, c); mesh_obj('lb', geo.box([0, 0, .22], [.17, .17, .22]), pole, c); mesh_obj('ld', geo.box([.105, 0, 1.0], [.012, .07, .22]), pole, c)
    for sg in (-1, 1):
        s = np.linspace(0, 1, 20); arm = np.stack([0 * s, sg * A * s, H - .3 + .42 * np.sin(s * np.pi / 2)], 1)
        mesh_obj('la', geo.tube(arm, [1, 0, 0], .034, .034, n=10), pole, c)
        mesh_obj('lh', geo.superellipsoid([0, sg * (A + .26), H + .145], [.150, .40, .070], .7, .75, 20, 36), pole, c)
        g = geo.superellipsoid([0, sg * (A + .30), H + .11], [.115, .25, .055], .9, .85, 20, 36); mesh_obj('le', g.sub(g.V[g.F].mean(1)[:, 2] < H + .105), bowl, c)
    alive = np.r_[mo.LAMPS, np.arange(mo.LAMPS[-1] + mo.LAMP_DX, 1300, mo.LAMP_DX)]
    for x in alive:
        inst(c, (x, mo.LAMP_Y, .14))
    c = coll('prom'); h = mo.PROM_H
    mesh_obj('pp', geo.join([cyl([0, 0, 0], [0, 0, h], .050, .036), cyl([0, 0, 0], [0, 0, .5], .085, .075), geo.superellipsoid([0, 0, h + .34], [.21, .21, .030], .8, 1., 12, 28)]), pole, c)
    n = N('globe'); gl = n.surf(n.node('Emission', Color=COOL, Strength=n.math('MULTIPLY', n.ramp(xyz(n, objco(n))[2], h + .02, h + .2, 1., .35), 90.))); gl.cycles.emission_sampling = 'NONE'
    mesh_obj('pg', geo.superellipsoid([0, 0, h + .15], [.090, .090, .15], 1., 1., 18, 28), gl, c)
    for x in np.r_[mo.PROMS, np.arange(mo.PROMS[-1] + mo.PROM_DX, 900, mo.PROM_DX)]:
        inst(c, (x, mo.PROM_Y - 1.0, .15))
    lc = coll('lights', True); rng = np.random.default_rng(2)
    for x in mo.LAMPS[(mo.LAMPS > x_near - 75) & (mo.LAMPS < x_near + 150)]:
        for s_ in (-1, 1):
            o = light('L', 'POINT', (x, mo.LAMP_Y + s_ * (A + .30), H + .16), 420., tuple(np.array(WARM) * [1, rng.uniform(.95, 1.05), rng.uniform(.9, 1.1)]), c=lc, shadow_soft_size=.10)
            l = o.data; l.use_nodes = True; t = l.node_tree; em = next(q for q in t.nodes if q.type == 'EMISSION')
            q = t.nodes.new('ShaderNodeTexIES'); q.mode = 'EXTERNAL'; q.filepath = ies; q.inputs['Strength'].default_value = rng.uniform(.92, 1.06) * .235
            t.links.new(q.outputs[0], em.inputs['Strength'])
    for x in mo.PROMS[(mo.PROMS > x_near - 30) & (mo.PROMS < x_near + 70)]:
        light('P', 'POINT', (x, mo.PROM_Y - 1.0, .15 + h - .08), 1150, COOL, c=lc, shadow_soft_size=.10)


# ---------------------------------------------------------------- everything else
def build_street(near=(-30., 235.), x_near=0.):
    LIVE.clear()
    sc = bpy.context.scene; x0, x1 = -400., 1500.; mid, half = (x0 + x1) / 2, (x1 - x0) / 2
    build_road(near)
    kerb = wet_stone('kerb', (.12, .118, .11), 1., .5); pave = wet_stone('pave', (.052, .044, .038), 1., .45, 1., bricks=2.2, flood=.09)
    soil = principled('soil', (.010, .014, .007), .9)
    B = lambda nm, y0, y1, z, m: mesh_obj(nm, geo.box([mid, (y0 + y1) / 2, z / 2 - .1], [half, (y1 - y0) / 2, z / 2 + .1]), m)
    # kerb stones with rounded noses, 0.9 m long, painted black/yellow by the median as on Gulf Street
    def stones(name, y0, y1, face, z, mats_):
        w = y1 - y0; s = np.linspace(0, np.pi / 2, 8); r = .025
        yy = np.r_[0, 0, r - r * np.cos(s), w]; zz = np.r_[-.1, 0, z - r + r * np.sin(s), z]
        if face < 0: yy = w - yy
        for k, mt in enumerate(mats_):
            c = coll(f'{name}{k}'); L = .892; P = np.stack([np.stack([np.full_like(yy, x), y0 + yy, zz], 1) for x in (0, .006, .006, L - .006, L - .006, L)]); P[0, :, 2] -= .004; P[-1, :, 2] -= .004
            g = geo.grid(P)
            if (g.A['n'][:, 2]).sum() < 0: g.F, g.A['n'] = g.F[:, ::-1], -g.A['n']
            mesh_obj(name + '_', g, mt, c)
            for x in np.arange(near[0] - 60 + .9 * k, near[1] + 120, .9 * len(mats_)):
                inst(c, (x, 0, 0))
    yl = wet_stone('kerb_y', (.42, .27, .035), 1., .5); bk = wet_stone('kerb_k', (.018, .018, .018), 1., .5)
    stones('ks_r', -5.85, -5.55, -1, .15, [kerb]); stones('ks_m1', 5.55, 5.85, 1, .16, [yl, bk]); stones('ks_m2', 9.5, 9.8, -1, .16, [yl, bk]); stones('ks_l', 21., 21.3, 1, .15, [kerb])
    for a in ((-5.84, -5.56, .13), (5.56, 5.84, .14), (9.51, 9.79, .14), (21.01, 21.29, .13)): B('kfill', *a, kerb)
    B('walk', -14.2, -5.85, .15, pave); B('median', 5.85, 9.5, .13, soil); B('walk_l', 21.3, 27., .15, pave)
    quad('ground_l', [mid, 80, -.02], [half, 0, 0], [0, 54, 0], soil)
    # median planting: clipped ground cover
    c = coll('shrub'); r = np.random.default_rng(3); n_ = 5200; p = np.stack([r.uniform(0, 3, n_), r.uniform(5.95, 9.4, n_), .13 + r.uniform(0, .26, n_)**1.0], 1); d = r.standard_normal((n_, 3)); d[:, 2] = np.abs(d[:, 2]) + .4; d /= np.linalg.norm(d, axis=1, keepdims=True); s = np.cross(d, r.standard_normal((n_, 3))); s /= np.linalg.norm(s, axis=1, keepdims=True); L = r.uniform(.03, .07, (n_, 1))
    V = np.stack([p - s * L * .3, p + s * L * .3, p + d * L], 1).reshape(-1, 3); nn = np.cross(s, d); nn *= np.sign(nn[:, 2:3] + 1e-9)
    mesh_obj('shrub_', geo.M(V, np.arange(3 * n_).reshape(-1, 3), {'n': np.repeat(nn, 3, 0)}), principled('leaf', (.018, .034, .012), .35, spec=.6), c)
    for x in np.arange(near[0] - 30, near[1] + 90, 3.): inst(c, (x, 0, 0), 0, 1.)
    # drain grates along the gutter
    iron = principled('iron', (.045, .043, .040), .42, .8); c = coll('grate')
    mesh_obj('grate_', geo.join([geo.box([0, -5.36, .000], [.30, .016, .006]), geo.box([0, -5.04, .000], [.30, .016, .006])] + [geo.box([x, -5.20, .000], [.012, .17, .006]) for x in np.linspace(-.29, .29, 11)]), iron, c); quad('gr_b', [0, -5.2, -.002], [.29, 0, 0], [0, .16, 0], principled('hole', (.001, .001, .001), 1.), c)
    for x in np.arange(near[0] - 9.5, near[1] + 60, 18.): inst(c, (x, 0, .003))
    # sea and promenade
    n = N('sea'); P = geom(n); w = noise(n, P, 1., 5., .6, (.35, .8, 0))
    quad('sea', [900, -1010, -1.6], [2600, 0, 0], [0, 995, 0], n.surf(n.node('BsdfPrincipled', Base_Color=(.002, .005, .007), Roughness=.12, Normal=bump(n, w, .9, .9))))
    wall = wet_stone('wall', (.20, .185, .16), .6); B('seawall', -14.7, -14.2, .62, wall)
    steel = principled('rail', (.24, .25, .26), .28, 1)
    mesh_obj('rail', geo.box([mid, -14.45, 1.08], [half, .022, .022]), steel); mesh_obj('rail2', geo.box([mid, -14.45, .86], [half, .010, .010]), steel)
    c = coll('post'); mesh_obj('post_', cyl([0, -14.45, .6], [0, -14.45, 1.08], .02), steel, c)
    for x in np.arange(near[0] - 40, near[1] + 200, 1.8): inst(c, (x, 0, 0))
    # raised reflective studs
    stud = principled('stud', (.42, .42, .40), .35); ref = principled('stud_r', (.75, .75, .72), .08, coat=1., emit=(1, .93, .80), strength=.25); c = coll('stud')
    b = geo.box([0, 0, .006], [.052, .052, .006]); up = b.V[:, 2] > .006; b.V[up, :2] *= .74; mesh_obj('stud_', b, stud, c)
    for sx in (-1, 1): quad('stud_l', [sx * .0462, 0, .0066], [0, sx * .032, 0], [-sx * .0060, 0, .0042], ref, c)
    for x in np.arange(-306., 700., 9.0):
        for y in (1.8, -1.8, 13.6, 17.2): inst(c, (x + 6.3, y, .001))
        for y in (4.92, -4.92): inst(c, (x + 1.8, y, .001))
    build_lamps(x_near)

    # palms: nine individuals, never the same neighbour, size or heading
    n = N('trunk'); co = objco(n); z = xyz(n, co)[2]; nz = noise(n, co, 9., 5., .65)
    trunk = n.surf(n.node('BsdfPrincipled', Base_Color=n.mixc(nz, (.030, .021, .014), (.105, .076, .050)), Roughness=.55, Coat_Weight=.35, Coat_Roughness=.25, Normal=bump(n, noise(n, co, 34., 4., .6, (1, 1, .3)), .02, .8)))
    n = N('frond'); oi = n.t.nodes.new('ShaderNodeObjectInfo').outputs['Random']; nz = noise(n, objco(n), 5., 3.)
    col = n.mixc(n.math('ADD', n.math('MULTIPLY', nz, .8), n.math('MULTIPLY', oi, .35)), (.012, .030, .010), (.060, .070, .022))
    frond = n.surf(n.node('AddShader', i0=n.node('BsdfPrincipled', Base_Color=col, Roughness=.34, Specular_IOR_Level=.55), i1=n.node('BsdfTranslucent', Color=n.vmath('SCALE', col, scale=.7))))
    mats = dict(trunk=trunk, frond=frond, stem=principled('stem', (.060, .058, .022), .5), fairy=emis('fairy', (1, .58, .24), 20))
    ps = [coll(f'palm{k}') for k in range(9)]
    for k, c in enumerate(ps): palm(k + 1, c, mats, k in (1, 4, 7))
    rng = np.random.default_rng(5); last = -1
    def pick():
        nonlocal last
        k = rng.integers(9)
        while k == last: k = rng.integers(9)
        last = k; return ps[k]
    for i, x in enumerate(np.arange(near[0] - 110, 900., 8.6)):
        if rng.random() > .10: inst(pick(), (x + rng.uniform(-1.6, 1.6), -7.7 + rng.uniform(-.25, .25), .12), rng.uniform(0, 6.28), rng.uniform(.82, 1.16))
        if i % 3 != 1: inst(pick(), (x + 4.5 + rng.uniform(-1.3, 1.3), mo.LAMP_Y + rng.uniform(-.4, .4), .10), rng.uniform(0, 6.28), rng.uniform(.72, 1.02))
        if rng.random() < .75: inst(pick(), (x + rng.uniform(-3, 3), rng.uniform(24, 38), .1), rng.uniform(0, 6.28), rng.uniform(.8, 1.1))

    # city side
    def facade(k, s):
        n = N(f'win{k}'); uv = n.t.nodes.new('ShaderNodeTexCoord').outputs['UV']; im = tex(n, f'win{k}', uv, False)
        w = noise(n, geom(n), .35, 3.)
        m = n.surf(n.node('BsdfPrincipled', Base_Color=n.vmath('SCALE', (.060, .056, .050), scale=n.ramp(w, .3, .7, .6, 1.2)), Roughness=.35, Coat_Weight=.4, Coat_Roughness=.1, Emission_Color=n.vmath('ADD', n.vmath('SCALE', im, scale=s), n.vmath('SCALE', (.030, .024, .019), scale=n.math('ADD', n.math('MULTIPLY', n.math('EXPONENT', n.math('MULTIPLY', xyz(n, geom(n))[2], -.09)), 1.0), .16))), Emission_Strength=1.)); m.cycles.emission_sampling = 'NONE'; return m
    wins = [facade(k, 1.15) for k in range(4)]; dims = [(18, 58), (30, 40), (16, 96), (40, 30)]
    x = -400.; rng = np.random.default_rng(11); i = 0
    def front(k):
        n = N(f'shop{k}'); im = tex(n, f'shop{k}', n.t.nodes.new('ShaderNodeTexCoord').outputs['UV'], False); m = n.surf(n.node('Emission', Color=im, Strength=1.7)); m.cycles.emission_sampling = 'NONE'; return m
    shop = [front(k) for k in range(4)]
    slab = principled('slab', (.075, .070, .062), .5, coat=.3)
    while x < 1300:
        k = int(rng.integers(4)); w, hh = dims[k]; w *= rng.uniform(.85, 1.15); hh *= rng.uniform(.30, .95); d = rng.uniform(14, 24); y = rng.uniform(46, 74); u = rng.uniform(.6, 1.); a = rng.uniform(0, 1 - u) if u < 1 else 0
        quad(f'bf{i}', [x + w / 2, y, hh / 2], [-w / 2, 0, 0], [0, 0, hh / 2], wins[k], uv=(a, 0, a + u, u))
        for sx in (-1, 1): quad(f'bs{i}{sx}', [x + w / 2 + sx * w / 2, y + d / 2, hh / 2], [0, sx * d / 2, 0], [0, 0, hh / 2], wins[(k + 1) % 4], uv=(.1, .1, .7, .8))
        for zz in np.arange(3.6, hh, 3.6 if k != 2 else 7.2): mesh_obj('slab', geo.box([x + w / 2, y - .35, zz], [w / 2, .35, .09]), slab)
        if rng.random() < .8:           # ground floor frontage and canopy light
            q = min(w * .92, 15.2); quad(f'sh{i}', [x + w / 2, y - .75, 2.05], [q / 2, 0, 0], [0, 0, q / 7.6], shop[int(rng.integers(4))])
        x += w * rng.uniform(.55, 1.) + rng.uniform(0, 26); i += 1
    # skyline beyond the towers, faded by the haze pass
    far = facade(2, .9)
    for i in range(52):
        a = rng.uniform(-1, 1); xx = 1850 + a * 330; yy = -470 - i * 21 + rng.uniform(-10, 10); w = rng.uniform(20, 42); hh = rng.uniform(40, 230) * np.exp(-((i - 14) / 17)**2) + 24
        quad(f'sk{i}', [xx, yy, hh / 2], [0, -w / 2, 0], [0, 0, hh / 2], far)
    for i in range(60):
        xx = -500 + i * 36; hh = rng.uniform(14, 62); quad(f'shr{i}', [xx, -1500 + rng.uniform(-60, 60), hh / 2], [16, 0, 0], [0, 0, hh / 2], wins[int(rng.integers(4))])
    kuwait_towers(*mo.TOWERS)

    n = N('sign'); im = tex(n, 'sign', n.t.nodes.new('ShaderNodeTexCoord').outputs['UV'], False)
    sg = n.surf(n.node('BsdfPrincipled', Base_Color=im, Roughness=.35, Coat_Weight=.6, Emission_Color=im, Emission_Strength=.22)); sg.cycles.emission_sampling = 'NONE'
    pole = bpy.data.materials['pole']
    quad('sign', [mo.SIGN_X, -7.55, 3.55], [0, -1.30, 0], [0, 0, .73], sg); mesh_obj('signb', geo.box([mo.SIGN_X + .03, -7.55, 3.55], [.018, 1.31, .74]), pole)
    for y in (-6.8, -8.3): mesh_obj('sp', cyl([mo.SIGN_X + .08, y, .1], [mo.SIGN_X + .08, y, 4.2], .045), pole)
    # two or three cars very far away, the street itself stays empty
    hl, tl = emis('far_head', (1, .93, .82), 260), emis('far_tail', (1, .05, .02), 60); LIVE['traffic'] = []
    for x, y, v, m in ((x_near + 330, 12.2, -14., hl), (x_near + 520, 15.6, -15., hl), (x_near + 300, -3.4, 14., tl)):
        o = mesh_obj('traffic', geo.join([geo.superellipsoid([0, s_ * .68, .68], [.05, .085, .055], 1, 1, 10, 14) for s_ in (-1, 1)]), m); LIVE['traffic'].append((o, x, y, v))
    sky()


def sky():
    """City night HDRI for light and reflections at low level, overcast glow for the camera."""
    sc = bpy.context.scene; wd = bpy.data.worlds.new('sky'); sc.world = wd; wd.use_nodes = True; t = wd.node_tree; t.nodes.clear()
    class W_(N):
        def __init__(s): s.t = t
    n = W_(); d = n.t.nodes.new('ShaderNodeTexCoord').outputs['Generated']; z = xyz(n, d)[2]
    h = n.math('ADD', n.math('ABSOLUTE', z), .22)
    cl = n.node('TexNoise', Vector=n.vmath('DIVIDE', d, n.node('CombineXYZ', X=h, Y=h, Z=1.)), Scale=1.5, Detail=7., Roughness=.62)
    g = n.math('POWER', n.math('SUBTRACT', 1., n.math('ABSOLUTE', z), clamp=True), 5.)
    c1 = n.mixc(g, (.0075, .0125, .022), (.046, .043, .046)); c2 = n.mixc(n.ramp(cl, .34, .74), c1, n.mixc(g, (.020, .026, .038), (.070, .060, .056)))
    e = n.t.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(f'{HERE}/tex/scan/hansaplatz.hdr', check_existing=True)
    mp = n.t.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, math.radians(200)); n.link(d, mp.inputs[0]); n.link(mp.outputs[0], e.inputs[0])
    lp = n.t.nodes.new('ShaderNodeLightPath').outputs
    lim = n.vmath('MINIMUM', e.outputs[0], (3., 3., 3.))
    amb = n.vmath('ADD', c2, n.vmath('MULTIPLY', lim, (.10, .115, .14)))
    n.t.nodes; mix = n.mixc(lp['Is Camera Ray'], amb, c2)
    bg = n.node('Background', Color=mix, Strength=.85); o = t.nodes.new('ShaderNodeOutputWorld'); t.links.new(bg, o.inputs[0])


def kuwait_towers(X, Y):
    """Main tower 187 m with two spheres, water tower 147 m with one, lighting needle 113 m."""
    def conc(name, tint, s):
        n = N(name); P = geom(n); z = xyz(n, P)[2]; nm = xyz(n, geom(n, 'Normal'))
        f = n.math('ADD', n.ramp(z, 0., 150., 1., .35), n.ramp(z, 40., 0., 0., .8)); side = n.ramp(nm[1], -.9, .9, .35, 1.)
        rib = n.math('ADD', n.math('MULTIPLY', noise(n, P, .4, 3., .5, (1, 1, .1)), .4), .8)
        m = n.surf(n.node('Emission', Color=tint, Strength=n.math('MULTIPLY', n.math('MULTIPLY', n.math('MULTIPLY', f, side), rib), s))); m.cycles.emission_sampling = 'NONE'; return m
    n = N('kt_discs'); P = geom(n); nz = xyz(n, geom(n, 'Normal'))
    v = n.t.nodes.new('ShaderNodeTexVoronoi'); v.voronoi_dimensions = '3D'; n.link(P, v.inputs['Vector']); v.inputs['Scale'].default_value = .52; v.inputs['Randomness'].default_value = .35
    rnd = rgb(n, v.outputs['Color'])
    disc_c = n.mixc(rnd[0], (.010, .16, .34), n.mixc(rnd[1], (.02, .36, .40), (.10, .42, .22)))
    lit = n.math('MULTIPLY', n.ramp(nz[2], .85, -.75, .30, 1.), n.ramp(nz[1], -.9, .9, .45, 1.))
    c = n.mixc(n.ramp(v.outputs['Distance'], .60, .48), (.10, .11, .12), disc_c)
    m = n.node('Emission', Color=c, Strength=n.math('MULTIPLY', lit, 1.35)); discs = n.surf(n.node('AddShader', i0=m, i1=n.node('BsdfGlossy', Color=(.25, .25, .25), Roughness=.2))); discs.cycles.emission_sampling = 'NONE'
    shaft_m, spike = conc('kt_shaft', (.70, .73, .78), .42), conc('kt_spike', (.62, .60, .56), .30); band_m = emis('kt_band', (1., .72, .42), 2.2)

    def rev_(x, y, prof, m):
        a = geo.revolve(np.array(prof), 56); a.V = a.V[:, [0, 2, 1]] + [x, y, 0]; a.A['n'] = a.A['n'][:, [0, 2, 1]]
        if (a.A['n'][:, :2] * (a.V[:, :2] - [x, y])).sum() < 0: a.A['n'] *= -1
        mesh_obj('kt', a, m)
    taper = lambda H, r0, r1, p=1.35: [(r1 + (r0 - r1) * (1 - t)**p, H * t) for t in np.linspace(0, 1, 60)]
    ball = lambda x, y, z, r: mesh_obj('kb', geo.superellipsoid([x, y, z], [r, r, r], 1., 1., 64, 90), discs)
    rev_(X, Y, taper(150, 9.5, 2.4), shaft_m); rev_(X, Y, taper(187, 1.9, .2, 1.), spike); ball(X, Y, 80, 16.); ball(X, Y, 122, 9.3)
    rev_(X, Y, [(9.25, 124.2), (9.35, 125.2), (9.25, 126.2)], band_m); rev_(X, Y, [(15.9, 82.2), (16.05, 83.2), (15.9, 84.2)], band_m)
    x, y = X + 52, Y + 46
    rev_(x, y, taper(120, 8.5, 2.1), shaft_m); rev_(x, y, taper(147, 1.6, .2, 1.), spike); ball(x, y, 84, 15.2)
    rev_(X + 30, Y - 48, taper(113, 5., .35), shaft_m)
    for a, b, h in ((X, Y, 188), (x, y, 148), (X + 30, Y - 48, 114)): mesh_obj('kr', geo.superellipsoid([a, b, h], [.8] * 3, 1, 1, 8, 10), emis('beacon', (1, .05, .03), 14))


def set_time(f):
    t = f / mo.FPS
    x = mo.car_x(t)
    tracks(x); sway(t)
    for o, x0, y, v in LIVE.get('traffic', ()): o.location = (x0 + v * t, y, 0)
    for nm in ('water', 'kerb', 'pave', 'kerb_y', 'kerb_k', 'wall'):
        mt = bpy.data.materials.get(nm)
        for k in ('RIPPLE', 'RIPPLE2'):
            if mt and k in mt.node_tree.nodes: mt.node_tree.nodes[k].image = TEX(f'ripples/{f:04d}')
    for im in list(bpy.data.images):
        if im.users == 0: bpy.data.images.remove(im)

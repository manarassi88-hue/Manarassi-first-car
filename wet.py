"""Real water on the bodywork: instanced drops sized and oriented one by one, plus rivulets that run with gravity and airflow."""
import bpy, numpy as np
from scipy.spatial import cKDTree
from bl import *
import geo

SHEDS = ('paint', 'carbon', 'glass', 'clear', 'tail_cover', 'gloss_black')
CLASSES = ((.00045, .0008, 11000), (.0008, .0014, 4300), (.0014, .0024, 950), (.0024, .0040, 150))       # radius range (m), drops per square metre


def shapes(coll, mat, fine):
    """Sessile drops: footprint slightly irregular, belly sagging towards -y (down the panel)."""
    na, nr = (30, 9) if fine else (16, 5); rng = np.random.default_rng(1)
    for k in range(7):
        th = np.linspace(0, 2 * np.pi, na + 1); r = np.linspace(0, 1, nr + 1)
        a = 1 + sum(rng.normal(0, .075 / m) * np.cos(m * th + rng.uniform(0, 6.28)) for m in (2, 3, 4)); sag = rng.uniform(.0, .32); h = rng.uniform(.52, .78)
        R = r[:, None] * a[None]; x = R * np.cos(th); y = R * np.sin(th) * (1 + .10 * k / 6); y = y - sag * .5 * (1 - r[:, None]**2) * (h)
        z = h * (1 - r[:, None]**2.5)**.55 * np.ones_like(th); z[-1] = -.02
        g = geo.grid(np.stack([x, y, z], -1))
        if g.A['n'][:, 2].sum() < 0: g.F, g.A['n'] = g.F[:, ::-1], -g.A['n']
        g.A['n'][:na + 1] = [0, 0, 1]
        mesh_obj(f'dropshape{k}', g, mat, coll)


def frames(n, down):
    """Euler angles (XYZ) whose z axis is the surface normal and whose -y axis points down the panel."""
    d = down - (down * n).sum(1, keepdims=True) * n; bad = np.linalg.norm(d, axis=1) < .05; d[bad] = np.cross(n[bad], [0, 1, 0]); d = geo.unit(d)
    y = -d; x = np.cross(y, n); R = np.stack([x, y, n], 2)
    b = np.arcsin(np.clip(-R[:, 2, 0], -1, 1)); return np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), b, np.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)


def air(p):
    """Flow over the body at 40 km/h, which bends the run-off backwards: mostly gravity on the flanks, rearwards on top."""
    return np.stack([np.full(len(p), -.42), 0 * p[:, 0], np.full(len(p), -1.)], 1)


def sample(m, cams, focal_px, rng, lo, hi, dens, minpx):
    V = m.V[m.F]; c = V.mean(1); n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); a = np.linalg.norm(n, axis=1) / 2; nn = m.A['n'][m.F].mean(1)
    ok = np.zeros(len(c), bool)
    for cam, ax, cosf in cams:
        d = cam - c; L = np.linalg.norm(d, axis=1); u = d / L[:, None]
        ok |= ((u * nn).sum(1) > -.02) & ((-u @ ax) > cosf) & (hi * focal_px / L > minpx)
    idx = np.where(ok)[0]
    if not len(idx): return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    A = a[idx]; N = rng.poisson(A.sum() * dens); t = idx[np.searchsorted(np.cumsum(A), rng.random(N) * A.sum()).clip(0, len(idx) - 1)]
    u = rng.random((N, 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]; w = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1)
    p = (V[t] * w[..., None]).sum(1); nr = geo.unit((m.A['n'][m.F[t]] * w[..., None]).sum(1))
    return p, nr, lo * (hi / lo)**rng.random(N)**1.3


def rivulets(m, k, rng, tree, cams, focal_px, length):
    """Runs of water that started as a heavy drop and slid: a bulb at the head, a thinning beaded tail."""
    P, Nn, L = [], [], []
    V, NV = m.V, m.A['n']; pick = rng.choice(len(V), min(len(V), 4000), replace=False)
    out, tails = [], []
    near = [i for i in pick if any((((cam - V[i]) @ NV[i]) > 0) and ((V[i] - cam) @ ax > cosf * np.linalg.norm(V[i] - cam)) for cam, ax, cosf in cams)][:k]
    for i in near:
        p = V[i].copy(); r = rng.uniform(.0012, .0024); pts, ns = [], []; ph = rng.uniform(0, 6.28); n_ = int(length * rng.uniform(.3, 1.) / .002)
        for s in range(n_):
            d, j = tree.query(p); n = NV[j]; p = p - ((p - V[j]) @ n) * n
            if d > .006: break
            pts.append(p.copy()); ns.append(n); g = air(p[None])[0]; side = np.cross(n, g)
            g = g + side * (.35 * np.sin(s * .13 + ph) + .22 * np.sin(s * .37 + 2 * ph)); g = g - (g @ n) * n; L = np.linalg.norm(g)
            if L < .15: break
            p = p + g / L * .002
        if len(pts) < 14: continue
        pts, ns = np.array(pts), np.array(ns); t = np.linspace(0, 1, len(pts)); w = (.38 + .62 * t**6) * (1 + .18 * np.sin(t * len(pts) * .55 + ph)) * r
        w[:4] *= [.1, .4, .7, .9]
        tb = geo.tube(pts, ns, 1e-4, 1e-4, n=12)
        q = np.arange(len(tb.V)) // (len(tb.V) // len(pts)) if len(tb.V) % len(pts) == 0 else tb_index(tb, pts)
        out.append(geo.M(pts[q] + (tb.V - pts[q]) / 1e-4 * w[q][:, None] * (.62 * np.abs((geo.unit(tb.V - pts[q]) * ns[q]).sum(1)) + 1. * (1 - np.abs((geo.unit(tb.V - pts[q]) * ns[q]).sum(1))))[:, None], tb.F, {'n': tb.A['n']}))
        e = pts[-1]; tails.append((e, ns[-1], r * 1.5))
    return (geo.join(out) if out else None), tails


def tb_index(tb, pts):
    return cKDTree(pts).query(tb.V)[1]


def gn_instances(name, p, eul, s, pick, shapes_coll, parent):
    me = bpy.data.meshes.new(name); me.vertices.add(len(p)); me.vertices.foreach_set('co', p.astype(np.float32).ravel())
    for nm, ty, v, key in (('rot', 'FLOAT_VECTOR', eul, 'vector'), ('scl', 'FLOAT', s, 'value'), ('pick', 'INT', pick, 'value')):
        me.attributes.new(nm, ty, 'POINT').data.foreach_set(key, np.asarray(v, np.int32 if ty == 'INT' else np.float32).ravel())
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); ob.parent = parent
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nd = g.nodes; i, o = nd.new('NodeGroupInput'), nd.new('NodeGroupOutput'); ip = nd.new('GeometryNodeInstanceOnPoints'); ci = nd.new('GeometryNodeCollectionInfo'); ci.inputs[0].default_value = shapes_coll; ci.inputs['Separate Children'].default_value = True
    def attr(nm, ty):
        a = nd.new('GeometryNodeInputNamedAttribute'); a.data_type = ty; a.inputs[0].default_value = nm; return a.outputs[0]
    L = g.links.new; L(i.outputs[0], ip.inputs['Points']); L(ci.outputs[0], ip.inputs['Instance']); ip.inputs['Pick Instance'].default_value = True
    L(attr('pick', 'INT'), ip.inputs['Instance Index']); L(attr('rot', 'FLOAT_VECTOR'), ip.inputs['Rotation']); L(attr('scl', 'FLOAT'), ip.inputs['Scale']); L(ip.outputs[0], o.inputs[0])
    ob.modifiers.new('drops', 'NODES').node_group = g
    return ob


def soak(parts, mat, root, cams, focal_px, wiped=None, seed=3, minpx=.55, cap=260000):
    """cams: list of (position in car space, view axis, cosine of the half field)."""
    rng = np.random.default_rng(seed); sc = bpy.data.collections.new('dropshapes'); fine = min(np.linalg.norm(c[0] - [1.4 if c[0][0] > 0 else -1.4, .5, .6]) for c in cams) < 3.2; shapes(sc, mat, fine)
    PP, NN, RR, runs = [], [], [], []
    for k, v in parts.items():
        if k[0] == '_' or v[1] not in SHEDS or k in ('hl_inner', 'kid_slats', 'kid_ring', 'belt', 'trim', 'glass_front_frit', 'glass_rear_frit'): continue
        m = v[0]
        if k.startswith('glass'): m = m.sub(np.arange(len(m.F)) < len(m.F) // 2)              # outer pane only
        p, n, r = [], [], []
        f = {'glass': .75, 'carbon': .8}.get(v[1], 1.)
        for lo, hi, dens in CLASSES:
            q = sample(m, cams, focal_px, rng, lo, hi, dens * f, minpx); p.append(q[0]); n.append(q[1]); r.append(q[2])
        p, n, r = map(np.concatenate, (p, n, r))
        if not len(p): continue
        if v[1] in ('paint', 'glass') and len(p) > 400:
            tree = cKDTree(m.V); g, tl = rivulets(m, 46 if k in ('wall', 'glass_side') else 26, rng, tree, cams, focal_px, .32)
            if g is not None:
                o = mesh_obj('run_' + k, g, mat); o.parent = root; gt = cKDTree(g.V); d = gt.query(p, distance_upper_bound=.02)[0]; q = d > .0022 + r; p, n, r = p[q], n[q], r[q]
                e = np.array([t[0] for t in tl]); p = np.vstack([p, e]); n = np.vstack([n, [t[1] for t in tl]]); r = np.r_[r, [t[2] for t in tl]]
        if k == 'glass_front' and wiped is not None:
            q = ~wiped(p) | ((r < .0011) & (rng.random(len(r)) < .25)); p, n, r = p[q], n[q], r[q]
        PP.append(p); NN.append(n); RR.append(r)
    if not PP: print('drops on the body: 0', flush=True); return
    p, n, r = map(np.concatenate, (PP, NN, RR))
    px = np.min([np.linalg.norm(c[0] - p, axis=1) for c in cams], 0); q = r * focal_px / px > minpx; p, n, r = p[q], n[q], r[q]
    # larger drops swallow what they touch
    o = np.argsort(-r); p, n, r = p[o], n[o], r[o]; pr = cKDTree(p).query_pairs(.0055, output_type='ndarray')
    if len(pr):
        a, b = np.minimum(pr[:, 0], pr[:, 1]), np.maximum(pr[:, 0], pr[:, 1]); hit = np.linalg.norm(p[a] - p[b], axis=1) < .92 * (r[a] + r[b]); kill = np.zeros(len(p), bool); kill[b[hit]] = True; p, n, r = p[~kill], n[~kill], r[~kill]
    if len(p) > cap: p, n, r = p[:cap], n[:cap], r[:cap]
    if len(p): gn_instances('drops', p - n * r[:, None] * .01, frames(n, air(p)), r, rng.integers(0, 7, len(p)), sc, root)
    print('drops on the body:', len(p), flush=True)

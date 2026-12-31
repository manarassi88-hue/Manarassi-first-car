"""Small mesh toolkit: triangle meshes with smooth normals, cut along scalar fields."""
import numpy as np
from numba import njit, prange


class M:
    """Triangle mesh. A holds per-vertex attributes (always contains 'n', the smooth normal)."""

    def __init__(s, V, F, A):
        s.V, s.F, s.A = np.asarray(V, float), np.asarray(F, np.int64), A

    def compact(s):
        used = np.unique(s.F)
        remap = np.full(len(s.V), -1)
        remap[used] = np.arange(len(used))
        return M(s.V[used], remap[s.F], {k: v[used] for k, v in s.A.items()})

    def sub(s, mask):
        return M(s.V, s.F[mask], s.A).compact()

    def mirror(s):
        A = dict(s.A)
        A['n'] = s.A['n'] * [1, -1, 1]
        return M(s.V * [1, -1, 1], s.F[:, ::-1], A)


def join(ms):
    ms = [m for m in ms if m is not None and len(m.F)]
    off = np.cumsum([0] + [len(m.V) for m in ms])
    return M(np.vstack([m.V for m in ms]), np.vstack([m.F + o for m, o in zip(ms, off)]),
             {'n': np.vstack([m.A['n'] for m in ms])})


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid(P, attrs=None, flip=False):
    """Mesh from a (nu, nv, 3) point grid with normals from finite differences."""
    nu, nv, _ = P.shape
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    n = unit(np.cross(du, dv))
    if flip:
        n = -n
    idx = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    if flip:
        F = F[:, ::-1]
    A = {'n': n.reshape(-1, 3)}
    for k, v in (attrs or {}).items():
        A[k] = v.reshape(nu * nv, *v.shape[2:])
    return M(P.reshape(-1, 3), F, A)


def cut(m, f):
    """Split triangles along f == 0 so that no triangle straddles it."""
    f = np.where(np.abs(f) < 1e-7, 1e-7, f)
    s = f[m.F] > 0
    cnt = s.sum(1)
    mixed = (cnt == 1) | (cnt == 2)
    if not mixed.any():
        return m
    T, S = m.F[mixed], s[mixed]
    lone_val = S.sum(1) == 1
    lone = np.argmax(S == lone_val[:, None], axis=1)
    r = np.arange(len(T))
    a, b, c = T[r, lone], T[r, (lone + 1) % 3], T[r, (lone + 2) % 3]
    E = np.concatenate([np.sort(np.stack([a, b], 1), 1), np.sort(np.stack([a, c], 1), 1)])
    U, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    t = f[U[:, 0]] / (f[U[:, 0]] - f[U[:, 1]])
    n0 = len(m.V)

    def lerp(X):
        tt = t.reshape(-1, *([1] * (X.ndim - 1)))
        return np.concatenate([X, X[U[:, 0]] * (1 - tt) + X[U[:, 1]] * tt])

    p, q = n0 + inv[:len(T)], n0 + inv[len(T):]
    F = np.concatenate([m.F[~mixed], np.stack([a, p, q], 1), np.stack([p, b, c], 1), np.stack([p, c, q], 1)])
    A = {k: lerp(v) for k, v in m.A.items()}
    A['n'] = unit(A['n'])
    return M(lerp(m.V), F, A)


def refine(m, sel, levels=1):
    """Split selected triangles 1:4. Midpoints stay on the parent edges, so no cracks open."""
    for _ in range(levels):
        T = m.F[sel]
        E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
        U, inv = np.unique(E, axis=0, return_inverse=True)
        inv = inv.ravel() + len(m.V)
        k = len(T)
        a, b, c = T.T
        p, q, r = inv[:k], inv[k:2 * k], inv[2 * k:]
        new = np.concatenate([np.stack(t, 1) for t in ((a, p, r), (p, b, q), (r, q, c), (p, q, r))])
        A = {n: np.concatenate([v, .5 * (v[U[:, 0]] + v[U[:, 1]])]) for n, v in m.A.items()}
        A['n'] = unit(A['n'])
        F = np.concatenate([m.F[~sel], new])
        m = M(np.concatenate([m.V, .5 * (m.V[U[:, 0]] + m.V[U[:, 1]])]), F, A)
        sel = np.r_[np.zeros(len(F) - len(new), bool), np.ones(len(new), bool)]
    return m


def face_mean(m, f):
    return f[m.F].mean(1)


def boundary(m):
    """Directed boundary edges."""
    E = np.concatenate([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]])
    key = np.sort(E, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return E[cnt[inv.ravel()] == 1]


def recess(m, depth, walls=True, back=True):
    """Copy of a surface patch pushed inwards along its normals, plus side walls."""
    parts = []
    d = depth if np.ndim(depth) == 0 else np.asarray(depth)[:, None]
    B = m.V - m.A['n'] * d
    if back:
        parts.append(M(B, m.F, {'n': m.A['n']}))
    if walls:
        E = boundary(m)
        n = len(E)
        p0, p1, q0, q1 = m.V[E[:, 0]], m.V[E[:, 1]], B[E[:, 0]], B[E[:, 1]]
        V = np.concatenate([p0, p1, q1, q0])
        i = np.arange(n)
        F = np.concatenate([np.stack([i, i + 2 * n, i + n], 1), np.stack([i, i + 3 * n, i + 2 * n], 1)])
        N = unit(np.cross(q0 - p0, p1 - p0))
        parts.append(M(V, F, {'n': np.tile(N, (4, 1))}))
    return join(parts)


@njit(parallel=True, cache=True)
def _sdf(px, py, qx, qy, closed):
    n, m = len(px), len(qx)
    out = np.empty(n)
    last = m if closed else m - 1
    for i in prange(n):
        best, inside = 1e30, False
        for j in range(last):
            k = (j + 1) % m
            ax, ay, bx, by = qx[j], qy[j], qx[k], qy[k]
            ex, ey = bx - ax, by - ay
            l2 = ex * ex + ey * ey + 1e-18
            t = ((px[i] - ax) * ex + (py[i] - ay) * ey) / l2
            t = min(1.0, max(0.0, t))
            dx, dy = px[i] - ax - t * ex, py[i] - ay - t * ey
            d = dx * dx + dy * dy
            if d < best:
                best = d
            if closed and (ay > py[i]) != (by > py[i]) and px[i] < ex * (py[i] - ay) / (by - ay) + ax:
                inside = not inside
        out[i] = -np.sqrt(best) if inside else np.sqrt(best)
    return out


def sdf(p, q, poly, closed=True):
    poly = np.asarray(poly, float)
    return _sdf(np.ascontiguousarray(p, float), np.ascontiguousarray(q, float),
                np.ascontiguousarray(poly[:, 0]), np.ascontiguousarray(poly[:, 1]), closed)


def smooth_poly(pts, closed=True, n=24, tension=0.5):
    """Catmull-Rom through points."""
    P = np.asarray(pts, float)
    m = len(P)
    out = []
    rng = range(m) if closed else range(m - 1)
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    for i in rng:
        if closed:
            p0, p1, p2, p3 = P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]
        else:
            p1, p2 = P[i], P[i + 1]
            p0 = P[i - 1] if i > 0 else 2 * p1 - p2
            p3 = P[i + 2] if i + 2 < m else 2 * p2 - p1
        m1, m2 = tension * (p2 - p0), tension * (p3 - p1)
        out.append((2 * t**3 - 3 * t**2 + 1) * p1 + (t**3 - 2 * t**2 + t) * m1 + (-2 * t**3 + 3 * t**2) * p2 + (t**3 - t**2) * m2)
    if not closed:
        out.append(P[-1:])
    return np.vstack(out)


def round_poly(pts, r, n=8):
    """Closed polygon with corners rounded by radius r (scalar or per corner)."""
    P = np.asarray(pts, float)
    m = len(P)
    r = np.broadcast_to(r, m)
    out = []
    for i in range(m):
        a, b, c = P[i - 1], P[i], P[(i + 1) % m]
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        k = min(r[i], lu * .48, lv * .48)
        p, q = b + u / lu * k, b + v / lv * k
        t = np.linspace(0, 1, n)[:, None]
        out.append((1 - t)**2 * p + 2 * t * (1 - t) * b + t**2 * q)
    return np.vstack(out)


def resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(2, int(round(d[-1] / step)) + 1)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P[:, k]) for k in range(P.shape[1])], 1)


def tube(path, up, ru, rv, closed=False, n=12, taper=False, power=2.0):
    """Sweep a superellipse section (ru along binormal, rv along up) along a path."""
    P = np.asarray(path, float)
    m = len(P)
    if closed:
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    else:
        T = unit(np.gradient(P, axis=0))
    U = np.broadcast_to(np.asarray(up, float), P.shape)
    U = unit(U - (U * T).sum(1, keepdims=True) * T)
    B = np.cross(T, U)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    c2 = np.sign(c) * np.abs(c)**(2 / power)
    s2 = np.sign(s) * np.abs(s)**(2 / power)
    k = np.ones(m)
    if taper and not closed:
        e = np.linspace(0, 1, m)
        k = np.clip(np.minimum(e, 1 - e) / .04, 0, 1)**.5
        k = np.maximum(k, .02)
    ring = P[:, None] + (B[:, None] * c2[None, :, None] * ru + U[:, None] * s2[None, :, None] * rv) * k[:, None, None]
    N = unit(B[:, None] * (c[None, :, None] / ru) + U[:, None] * (s[None, :, None] / rv))
    idx = np.arange(m * n).reshape(m, n)
    i2 = np.roll(idx, -1, 0) if closed else idx[1:]
    i1 = idx if closed else idx[:-1]
    a, b, c_, d = i1, i2, np.roll(i2, -1, 1), np.roll(i1, -1, 1)
    F = np.concatenate([np.stack([a, b, c_], -1).reshape(-1, 3), np.stack([a, c_, d], -1).reshape(-1, 3)])
    # orient outwards
    V = ring.reshape(-1, 3)
    NN = N.reshape(-1, 3)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * NN[F[:, 0]]).sum() < 0:
        F = F[:, ::-1]
    return M(V, F, {'n': NN})


def revolve(prof, n=96, axis='y', smooth_break=None):
    """Revolve (radius, axial) profile around the y axis."""
    pr = np.asarray(prof, float)
    th = np.linspace(0, 2 * np.pi, n + 1)
    P = np.stack([np.outer(pr[:, 0], np.cos(th)), np.repeat(pr[:, 1:2], n + 1, 1), np.outer(pr[:, 0], np.sin(th))], -1)
    return grid(P)


def superellipsoid(c, r, e1=.6, e2=.6, nu=48, nv=64):
    u = np.linspace(-np.pi / 2, np.pi / 2, nu)
    v = np.linspace(-np.pi, np.pi, nv)
    f = lambda w, e: np.sign(w) * np.abs(w)**e
    U, V = np.meshgrid(u, v, indexing='ij')
    X = f(np.cos(U), e1) * f(np.cos(V), e2)
    Y = f(np.cos(U), e1) * f(np.sin(V), e2)
    Z = f(np.sin(U), e1)
    P = np.stack([X, Y, Z], -1) * r + c
    m = grid(P)
    N = np.stack([f(np.cos(U), 2 - e1) * f(np.cos(V), 2 - e2), f(np.cos(U), 2 - e1) * f(np.sin(V), 2 - e2), f(np.sin(U), 2 - e1)], -1) / np.asarray(r)
    m.A['n'] = unit(N.reshape(-1, 3))
    fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
    if (fn * m.A['n'][m.F[:, 0]]).sum() < 0:
        m.F = m.F[:, ::-1]
    return m


def box(c, h):
    """Axis aligned box, centre c, half sizes h, flat normals."""
    c, h = np.asarray(c, float), np.asarray(h, float)
    V, F, N = [], [], []
    for ax in range(3):
        for sg in (-1, 1):
            n = np.zeros(3)
            n[ax] = sg
            u, w = np.roll(np.eye(3)[ax], 1), np.roll(np.eye(3)[ax], 2)
            q = [n + a * u + b * w for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            k = len(V)
            V += [c + h * p for p in q]
            N += [n] * 4
            f = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n) < 0:
                f = [x[::-1] for x in f]
            F += f
    return M(np.array(V), np.array(F), {'n': np.array(N)})

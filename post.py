"""post.py OUT_DIR IN_DIR FRAMES : rainy air, 3-D rain, tyre spray, splashes, lens and film finish over the 32-bit renders.
Everything is placed in the same world as the render, occluded by its depth and lit by the same lamps."""
import sys, os, math, argparse, numpy as np, cv2
from numba import njit, prange
import motion as mo

HERE = os.path.dirname(os.path.abspath(__file__)); WARM, COOL = np.array(mo.WARM), np.array(mo.COOL)
RT, V = mo.RT, mo.V
WHEELS = ((1.405, .774, .115), (1.405, -.774, .115), (-1.405, .794, .128), (-1.405, -.794, .128))
WIND = np.array([-1.3, 1.1, 0.])
# global balance of the added layers, in render units
SKY = np.array([.0150, .0180, .0250])            # radiance of the overcast sky in the renders: distant haze converges to exactly this
K = dict(air=1.0, rain=1.0, spray=1.0, mist=1.0, splash=1.0)


class Cam:
    def __init__(s, t, shot, w, h):
        s.pos, tgt, roll, s.lens, s.fd, s.N = mo.camera(t, shot); s.w, s.h = w, h
        z = tgt - s.pos; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(x, z)
        c, q = math.cos(roll), math.sin(roll); s.x, s.y, s.z = x * c + y * q, y * c - x * q, z; s.f = s.lens / mo.GATE_H * h
        s.R = np.stack([s.x, s.y, s.z])

    def project(s, P):
        q = (P - s.pos) @ s.R.T; z = q[:, 2]; k = s.f / np.maximum(z, 1e-3)
        return s.w / 2 + q[:, 0] * k, s.h / 2 - q[:, 1] * k, z

    def coc(s, z):
        """Radius of the blur disc in pixels."""
        f = s.lens / 1000; A = f / s.N
        return .5 * A * f * np.abs(z - s.fd) / (np.maximum(z, .05) * max(s.fd - f, .05)) * s.h / (mo.GATE_H / 1000)


# ---------------------------------------------------------------- light in the air
def lamps(t):
    x = mo.car_x(t); L = []
    for a in mo.LAMPS[np.abs(mo.LAMPS - x) < 130]:
        for s in (-1, 1): L.append((a, mo.LAMP_Y + s * (mo.LAMP_ARM + .30), mo.LAMP_H + .16, 0, *(WARM * 1.0)))
    for a in mo.PROMS[(mo.PROMS > x - 40) & (mo.PROMS < x + 90)]: L.append((a, mo.PROM_Y - 1, mo.PROM_H + .07, 1, *(COOL * .20)))
    for s in (1, -1): L.append((x + 2.09, s * .665, .605, 2, *(COOL * .42)))
    for s in (1, -1): L.append((x - 2.40, s * .62, .82, 3, *(np.array([1, .03, .012]) * .012)))
    return np.array(L)


@njit(fastmath=True, cache=True)
def light_at(px, py, pz, vx, vy, vz, L, g, out):
    """Light scattered at a point towards the viewer. v: unit vector from the camera to the point."""
    out[0] = out[1] = out[2] = 0.
    for i in range(L.shape[0]):
        dx, dy, dz = px - L[i, 0], py - L[i, 1], pz - L[i, 2]; r2 = dx * dx + dy * dy + dz * dz + .04; r = math.sqrt(r2); k = L[i, 3]; a = 1.
        if k == 0:
            c = -dz / r
            if c < .10: continue
            a = min(1., (c - .10) / .16) * (.75 + .9 * (1 - c))
        elif k == 2:
            if dx < .02: continue
            u, v = abs(dy) / dx, dz / dx
            a = 10. * math.exp(-(u / .24)**2) * (math.exp(-((v + .035) / .045)**2) if v < 0.0 else .10 * math.exp(-(v / .02)**2)) + .55 * math.exp(-(u / .6)**2 - ((v + .06) / .2)**2)
        elif k == 3:
            if dx > -.01: continue
            a = -dx / r
        mu = (dx * -vx + dy * -vy + dz * -vz) / r            # cos between travel of light and direction to the viewer
        ph = (1 - g * g) / (1 + g * g - 2 * g * mu)**1.5 * .75 + .25
        e = a * ph / r2
        out[0] += e * L[i, 4]; out[1] += e * L[i, 5]; out[2] += e * L[i, 6]


@njit(parallel=True, fastmath=True, cache=True)
def froxels(w, h, zs, pos, R, f, W, H, L, amb, sig, x_car):
    """Cumulative in-scattering for a coarse grid of view rays."""
    nz = len(zs); O = np.zeros((nz, h, w, 3), np.float32)
    for j in prange(h):
        q = np.zeros(3); d = np.zeros(3)
        for i in range(w):
            cx = ((i + .5) / w - .5) * W / f; cy = (.5 - (j + .5) / h) * H / f; n = math.sqrt(1 + cx * cx + cy * cy)
            for a in range(3): d[a] = (R[0, a] * cx + R[1, a] * cy + R[2, a])
            acc = np.zeros(3); z0 = 0.
            for k in range(nz):
                z = zs[k]; m = .5 * (z0 + z); px, py, pz = pos[0] + d[0] * m, pos[1] + d[1] * m, pos[2] + d[2] * m
                if pz > -.2:
                    light_at(px, py, pz, d[0] / n, d[1] / n, d[2] / n, L, .72, q); s = sig * (1. + 1.4 * math.exp(-max(pz, 0.) / .8)) * math.exp(-sig * m * n) * (z - z0) * n
                    for a in range(3): acc[a] += (q[a] + amb[a]) * s
                for a in range(3): O[k, j, i, a] = acc[a]
                z0 = z
    return O


@njit(parallel=True, fastmath=True, cache=True)
def apply_air(img, D, O, zs, sig):
    H, W = D.shape; nz, h, w, _ = O.shape
    for j in prange(H):
        for i in range(W):
            z = D[j, i]; k = 0
            while k < nz - 2 and zs[k + 1] < z: k += 1
            a = min(1., max(0., (z - zs[k]) / (zs[k + 1] - zs[k]))) if z > zs[0] else 0.
            y = min(max((j + .5) * h / H - .5, 0), h - 1.001); x = min(max((i + .5) * w / W - .5, 0), w - 1.001); y0, x0 = int(y), int(x); fy, fx = y - y0, x - x0
            T = math.exp(-sig * z)
            for c in range(3):
                s = 0.
                for q, b in ((k, 1 - a), (k + 1, a)):
                    s += b * ((O[q, y0, x0, c] * (1 - fx) + O[q, y0, x0 + 1, c] * fx) * (1 - fy) + (O[q, y0 + 1, x0, c] * (1 - fx) + O[q, y0 + 1, x0 + 1, c] * fx) * fy)
                img[j, i, c] = img[j, i, c] * T + s


# ---------------------------------------------------------------- drops: every one a blurred segment
@njit(fastmath=True, cache=True)
def splat(buf, D, x0, y0, x1, y1, z, r, coc, col, soft):
    """Capsule of radius max(r, .6)+coc along the path of one exposure; col is radiance of the drop, energy spread over the capsule."""
    H, W = D.shape; rr = math.sqrt(r * r + coc * coc + .36); dx, dy = x1 - x0, y1 - y0; L = math.sqrt(dx * dx + dy * dy)
    e = 3.1416 * r * r / (2 * rr * L + 3.1416 * rr * rr)
    if e < 1e-6: return
    xa, xb = max(0, int(min(x0, x1) - rr - 1)), min(W - 1, int(max(x0, x1) + rr + 1)); ya, yb = max(0, int(min(y0, y1) - rr - 1)), min(H - 1, int(max(y0, y1) + rr + 1))
    if xa > xb or ya > yb: return
    L2 = max(L * L, 1e-6); edge = max(.8, .35 * coc)
    for y in range(ya, yb + 1):
        for x in range(xa, xb + 1):
            t = min(1., max(0., ((x + .5 - x0) * dx + (y + .5 - y0) * dy) / L2)); qx, qy = x + .5 - x0 - t * dx, y + .5 - y0 - t * dy; d = math.sqrt(qx * qx + qy * qy)
            a = min(1., max(0., (rr + edge * .5 - d) / edge))
            if a <= 0: continue
            v = min(1., max(0., (D[y, x] - z) / soft + 1.))
            if v <= 0: continue
            a *= e * v
            for c in range(3): buf[y, x, c] += a * col[c]


@njit(parallel=True, fastmath=True, cache=True)
def drops(D, X0, Y0, X1, Y1, Z, Rpx, C, P, cam, L, amb, gain, g, soft):
    H, W = D.shape; nt = 4; B = np.zeros((nt, H, W, 3), np.float32); n = len(X0)
    for th in prange(nt):
        q = np.zeros(3)
        for i in range(th, n, nt):
            vx, vy, vz = P[i, 0] - cam[0], P[i, 1] - cam[1], P[i, 2] - cam[2]; l = math.sqrt(vx * vx + vy * vy + vz * vz)
            light_at(P[i, 0], P[i, 1], P[i, 2], vx / l, vy / l, vz / l, L, g, q)
            for c in range(3): q[c] = (q[c] + amb[c]) * gain
            splat(B[th], D, X0[i], Y0[i], X1[i], Y1[i], Z[i], Rpx[i], C[i], q, soft)
    return B[0] + B[1] + B[2] + B[3]


def shoot(cam, cam0, cam1, D, P, vel, rad, L, amb, gain, g=.80, soft=.25, coc_max=60, keep=None):
    """P at mid exposure; vel in world units; both camera and drop move while the shutter is open."""
    h = mo.SHUTTER / mo.FPS / 2; x, y, z = cam.project(P); m = 40 + coc_max; ok = (z > .22) & (x > -m) & (x < cam.w + m) & (y > -m) & (y < cam.h + m)
    P, vel, rad = P[ok], vel[ok], rad[ok]; z = z[ok]
    x0, y0, z0 = cam0.project(P - vel * h); x1, y1, z1 = cam1.project(P + vel * h); ok = (z0 > .12) & (z1 > .12)
    C = np.minimum(cam.coc(z), coc_max); a = [np.ascontiguousarray(q[ok].astype(np.float32)) for q in (x0, y0, x1, y1, z, rad * cam.f / z, C)]
    return drops(D, *a, P[ok].astype(np.float64), cam.pos, L, amb, gain, g, soft)


def rain(cam, t, rng_seed, box, n, dmin, dmax):
    r = np.random.default_rng(rng_seed); B = np.array(box); P0 = r.random((n, 3)) * B; lam = 2.4e3
    d = dmin - np.log(1 - r.random(n) * (1 - math.exp(-lam * (dmax - dmin)))) / lam                    # Marshall-Palmer diameters
    vt = 9.65 - 10.3 * np.exp(-600 * d); v = WIND * (.8 + .4 * r.random((n, 1))) + np.stack([r.normal(0, .25, n), r.normal(0, .25, n), -vt], 1)
    c = cam.pos + cam.z * B.min() * .45; P = P0 + v * t; P = (P - c + B / 2) % B - B / 2 + c; k = P[:, 2] > .02
    return P[k], v[k], d[k] / 2


def spray(t, seed, n, mist=False):
    """Water leaving the four tyres: tread throw, sideways sheet from the contact patch, drag against still air."""
    r = np.random.default_rng(seed); T = 1.2 if mist else .50; out = []; xc = mo.car_x(t)
    for w, (wx, wy, hw) in enumerate(WHEELS):
        base = r.random(n); cyc = np.floor((t / T) - base + 10); age = ((t / T - base) % 1.) * T; age = age**1.0
        u = np.random.default_rng(seed + 100 + w).random((n, 8)); u = (u + (cyc[:, None] * np.array([.7548, .5698, .3247, .8191, .2851, .6180, .4142, .7320]))) % 1.
        side = np.sign(wy); kind = u[:, 0]; lat = (u[:, 1] * 2 - 1) * hw; ph = u[:, 2]**1.6 * 1.15
        # tread throw
        v = np.stack([V * (1 - np.cos(ph)) + .35 * V * u[:, 3] * (kind < .35), .5 * (u[:, 4] - .5) * 2, V * np.sin(ph) * (.35 + .65 * u[:, 5])], 1); p = np.stack([wx - RT * np.sin(ph) * .98, wy + lat, RT - RT * np.cos(ph)], 1)
        # squeezed sideways out of the patch
        q = kind < .66; s = np.where(u[:, 1] < .74, side, -side); a = .10 + .95 * u[:, 5]**1.7; sp = .5 + 3.6 * u[:, 6]**1.6
        v[q] = np.stack([V * (.25 + .60 * u[:, 3]), s * sp * np.cos(a), sp * np.sin(a) * 1.05], 1)[q]; p[q] = np.stack([wx + .07 - .24 * u[:, 2], wy + s * hw * (.92 + .22 * u[:, 4]), .006 + .05 * u[:, 7]**3], 1)[q]
        rad = (.00016 + .00085 * u[:, 7]**2.6) if not mist else .012 + .05 * u[:, 7]; tau = np.clip((rad * 2 / .001)**1.4 * .75, .055, 1.2) if not mist else .10 + .12 * u[:, 3]
        # carried back to the moment of birth, when the car was further behind; closed form for linear drag
        x_b = mo.car_x(t - age); air = np.stack([1.6 * np.exp(-age * 1.5), WIND[1] * .4 + 0 * age, 0 * age], 1); vt = np.array([0, 0, -1.]) * (np.minimum(9.81 * tau, 6.) if not mist else .25 + 0 * tau)[:, None]; dv = v - air - vt; e = np.exp(-age / tau)[:, None]
        pos = p + (air + vt) * age[:, None] + dv * tau[:, None] * (1 - e); vel = air + vt + dv * e; pos[:, 0] += x_b
        if mist: pos += np.stack([np.sin(7 * u[:, k] * 6 + 5 * age) for k in (1, 4, 6)], 1) * .10 * age[:, None]**.7
        k = pos[:, 2] > .003
        k &= ~((np.abs(pos[:, 1]) < .80) & (pos[:, 2] > .15) & (np.abs(pos[:, 0] - xc) < 2.15) & (np.hypot(pos[:, 0] - xc - wx, pos[:, 2] - RT) > RT + .06))      # caught by the body
        out.append((pos[k], vel[k], rad[k], age[k]))
    return [np.concatenate(q) for q in zip(*out)]


def splashes(cam, t, seed):
    """Drops striking the street around the lens: crowns of a few beads that live about 70 ms."""
    r = np.random.default_rng(seed); B = np.array([16., 11.]); n = 5200; T = .075; per = 11; c = (cam.pos + cam.z * 5)[:2]; ph = r.random(n); cyc = np.floor(t / T + ph); age = ((t / T + ph) % 1.) * T
    a = (r.random((n, 2)) + cyc[:, None] * np.array([.7548, .5698])) % 1.; p = (a * B - c + B / 2) % B - B / 2 + c
    th = r.random((n, per)) * 6.283; v = .25 + .55 * r.random((n, per)); up = .55 + .75 * r.random((n, per)); h = age[:, None]
    P = np.stack([p[:, None, 0] + np.cos(th) * v * h, p[:, None, 1] + np.sin(th) * v * h, .003 + up * h - 4.9 * h * h], -1).reshape(-1, 3); vel = np.stack([np.cos(th) * v, np.sin(th) * v, up - 9.81 * h], -1).reshape(-1, 3)
    k = P[:, 2] > .002; return P[k], vel[k], (.00025 + .0005 * r.random(n * per)**2)[k]


def body_splashes(t, seed):
    """Fine halo where rain bursts on the hood, roof and boot."""
    f = f'{HERE}/tex/up_faces.npy'
    if not os.path.exists(f):
        import car; q = []
        for k, v in car.cached().items():
            if k in ('hood', 'roof', 'trunk', 'wall', 'glass_front', 'glass_rear'):
                m = v[0]; c = m.V[m.F].mean(1); a = np.linalg.norm(np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]), axis=1); nz = m.A['n'][m.F].mean(1); w = a * np.clip(nz[:, 2] - .25, 0, None); i = np.random.default_rng(0).choice(len(c), 9000, p=w / w.sum()); q.append((np.hstack([c[i], nz[i]]), w.sum()))
        W = np.array([a for _, a in q]); r = np.random.default_rng(1); s = [x[r.choice(9000, int(20000 * a / W.sum()))] for (x, _), a in zip(q, W)]; np.save(f, np.vstack(s))
    A = np.load(f); r = np.random.default_rng(seed); n = 1500; per = 9; T = .06; ph = r.random(n); cyc = np.floor(t / T + ph).astype(int); age = ((t / T + ph) % 1.) * T; q = A[(r.integers(0, len(A), n) + cyc * 7919) % len(A)]
    d = r.normal(0, 1, (n, per, 3)) * .5 + q[:, None, 3:] * 1.0; d *= (.35 + .8 * r.random((n, per, 1))); h = age[:, None, None]; P = q[:, None, :3] + d * h + np.array([-.6, .1, -4.9]) * h * h * np.array([6, 6, 1.]); P[..., 0] += mo.car_x(t)
    return P.reshape(-1, 3), (d + [V, 0, 0]).reshape(-1, 3), .00018 + .0004 * r.random(n * per)**2


# ---------------------------------------------------------------- spray cloud
@njit(parallel=True, fastmath=True, cache=True)
def puffs(D, X, Y, Z, S, A, C, w, h):
    """Soft particles, far to near, as (premultiplied colour, transmittance)."""
    O = np.zeros((h, w, 4), np.float32); O[..., 3] = 1.
    for j in prange(h):
        for q in range(len(X)):
            s = S[q]; dy = (j + .5 - Y[q]) / s
            if abs(dy) > 2.6: continue
            for i in range(max(0, int(X[q] - 2.6 * s)), min(w, int(X[q] + 2.6 * s) + 1)):
                dx = (i + .5 - X[q]) / s; e = dx * dx + dy * dy
                if e > 6.7: continue
                v = min(1., max(0., (D[j, i] - Z[q]) / .35 + .5))
                a = A[q] * math.exp(-e) * v
                for c in range(3): O[j, i, c] = O[j, i, c] * (1 - a) + C[q, c] * a
                O[j, i, 3] *= 1 - a
    return O


@njit(parallel=True, cache=True)
def lit_points(P, cam, L, amb, g):
    n = len(P); O = np.zeros((n, 3), np.float32)
    for i in prange(n):
        q = np.zeros(3); v = P[i] - cam; l = math.sqrt((v * v).sum()); light_at(P[i, 0], P[i, 1], P[i, 2], v[0] / l, v[1] / l, v[2] / l, L, g, q)
        for c in range(3): O[i, c] = q[c] + amb[c]
    return O


def spray_cloud(img, D, cam, t, L, amb, gain, dens):
    P, v, r, age = spray(t, 77, 1500, True); x, y, z = cam.project(P); q = 2; k = (z > .35) & (x > -400) & (x < cam.w + 400); P, x, y, z, r, age = P[k], x[k], y[k], z[k], r[k], age[k]
    s = (r + .30 * age**.8) * cam.f / z / q; a = np.clip(dens * np.exp(-age * 2.0) * np.clip(age / .03, 0, 1) * (.05 / (r + .30 * age**.8)), 0, .35); o = np.argsort(-z)
    C = lit_points(P, cam.pos, L, amb, .75) * gain; w, h = cam.w // q, cam.h // q; Ds = cv2.resize(D, (w, h), interpolation=cv2.INTER_AREA)
    O = puffs(Ds.astype(np.float32), *[np.ascontiguousarray(u[o].astype(np.float32)) for u in (x / q, y / q, z, np.maximum(s, 1.2), a)], np.ascontiguousarray(C[o]), w, h)
    c = float(np.median(cam.coc(z))) / q if len(z) else 0
    if c > 1: O = cv2.GaussianBlur(O, (0, 0), min(c * .6, 14))
    O = cv2.resize(O, (cam.w, cam.h), interpolation=cv2.INTER_CUBIC); return img * np.clip(O[..., 3:], 0, 1) + np.maximum(O[..., :3], 0)


# ---------------------------------------------------------------- lens and film
def warp(img, mx, my):
    q = np.maximum(img, 0); q = q / (.2 + q)                                          # resample in a compressed space, otherwise the cubic kernel rings round every lamp
    q = np.clip(cv2.remap(q, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101), 0, .9995); return .2 * q / (1 - q)


def lens_drops(img, f, seed, n):
    """A few beads on the front element: inverted, out of focus, barely there."""
    H, W = img.shape[:2]; r = np.random.default_rng(seed); y, x = np.mgrid[0:H, 0:W].astype(np.float32); small = cv2.GaussianBlur(img, (0, 0), 9 * H / 1920)
    for _ in range(n):
        cx, cy = r.uniform(.04, .96) * W, r.uniform(.03, .60) * H
        if .22 * W < cx < .78 * W and cy > .28 * H: cx = r.choice([.08, .92]) * W
        R = r.uniform(.012, .034) * H; e = r.uniform(.85, 1.2); d = np.hypot((x - cx), (y - cy) * e) / R; j0, j1, i0, i1 = int(max(0, cy - 2 * R)), int(min(H, cy + 2 * R)), int(max(0, cx - 2 * R)), int(min(W, cx + 2 * R)); q = (slice(j0, j1), slice(i0, i1)); dd = d[q]
        a = np.clip((1.05 - dd) / .55, 0, 1); a = a * a * (3 - 2 * a) * r.uniform(.30, .55); sx, sy = cx - (x[q] - cx) * 3.2, cy - (y[q] - cy) * 3.2
        s = cv2.remap(small, np.clip(sx, 0, W - 1).astype(np.float32), np.clip(sy, 0, H - 1).astype(np.float32), cv2.INTER_LINEAR); s = np.maximum(s * (.85 + .35 * np.clip((dd - .5) * 2, 0, 1)[..., None]), small[q] * .92); img[q] = img[q] * (1 - a[..., None]) + s * a[..., None]
    return img


def finish(img, f, shot, look=True):
    H, W = img.shape[:2]; k = H / 1920; r = np.random.default_rng(f * 101 + 7)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); u, v = (x - W / 2) / (H / 2), (y - H / 2) / (H / 2); r2 = u * u + v * v
    out = []
    for c, ca in ((0, .00045), (1, 0.), (2, -.00045)):            # slight barrel and lateral colour, as on a used zoom
        m = 1 + .010 * (r2 - .35) + ca * r2; out.append(warp(img[..., c], W / 2 + u * m * H / 2, H / 2 + v * m * H / 2))
    img = np.maximum(np.stack(out, -1), 0); img *= (1 - .20 * np.clip(r2 / 1.32, 0, 1)**1.5)[..., None]
    # veiling glare and halation: a few per cent, only what a clean lens and film back would give
    capd = np.minimum(img, 14.); g = sum(w * cv2.GaussianBlur(capd, (0, 0), s * k) for s, w in ((5, .018), (18, .011), (70, .007), (230, .004))); img = img * .965 + g
    hot = np.maximum(img - 1.3, 0); hot = np.minimum(hot, 6.); img = img + cv2.GaussianBlur(hot, (0, 0), 9 * k) * np.array([.050, .013, .003])
    img = img * np.array(shot.get('wb', (.93, 1.0, 1.08))) * 2.**shot.get('ev', 0.)
    from view import agx
    a = np.clip(agx(img.astype(np.float32), 'AgX - High Contrast'), 0, 1)
    l = (a @ np.array([.2126, .7152, .0722]))[..., None]; a = l + (a - l) * .93
    sh, hi = np.clip(1 - l / .42, 0, 1)**1.5, np.clip((l - .45) / .5, 0, 1)
    a = a + sh * np.array([-.006, .000, .010]) + hi * np.array([.012, .003, -.010]) * (1 - hi * .6)
    n = r.standard_normal((H, W, 3)).astype(np.float32); n = .75 * cv2.GaussianBlur(n, (0, 0), .75 * max(k, .5)) * 1.9 + .35 * n; n = n * .45 + n[..., :1] * .65
    a = a + n * (.0036 + .0072 * np.sqrt(np.clip(l, 0, 1)) * (1 - .75 * l)); return np.clip(a, 0, 1)


def wheel_depth(cam, D, t):
    """Close every wheel with a solid disc, so nothing behind it leaks between the blurred spokes."""
    H, W = D.shape; y, x = np.mgrid[0:H, 0:W].astype(np.float32); d = np.stack([(x + .5 - W / 2) / cam.f, -(y + .5 - H / 2) / cam.f, np.ones_like(x)], -1) @ cam.R; out = D.copy(); xc = mo.car_x(t)
    for wx, wy, hw in WHEELS:
        face = wy + math.copysign(hw * .82, wy)
        if (cam.pos[1] - face) * math.copysign(1, wy) < .05: continue                          # only wheels turned towards the camera
        z = (face - cam.pos[1]) / np.where(np.abs(d[..., 1]) < 1e-5, 1e-5, d[..., 1]); px = cam.pos[0] + d[..., 0] * z - xc - wx; pz = cam.pos[2] + d[..., 2] * z - RT
        q = (z > .1) & (z < out + .45) & (px * px + pz * pz < (RT - .012)**2); out[q] = np.minimum(out[q], z[q])
    return out.astype(np.float32)


def title(img, f, f0=308):
    """«شوارع فارغة» in the empty sky of the last shot: display-referred, drawn right to left, faintly wet at the edges."""
    from PIL import Image, ImageDraw
    from art import font
    H, W = img.shape[:2]; k = W / 1080; a = min(max((f - f0) / 26, 0), 1); a = a * a * (3 - 2 * a)
    if a <= 0: return img
    m = Image.new('L', (W, H)); d = ImageDraw.Draw(m); d.text((W / 2, 392 * k), 'شوارع فارغة', font=font('notosansarabic', int(136 * k), 700), fill=255, anchor='mm')
    s = Image.new('L', (W, H)); d = ImageDraw.Draw(s); d.text((W / 2, 522 * k), 'شارع الخليج العربي  ·  الكويت', font=font('notosansarabic', int(38 * k), 500), fill=255, anchor='mm')
    m, s = np.asarray(m, np.float32) / 255, np.asarray(s, np.float32) / 255; x = np.linspace(1, 0, W)[None]                          # x runs from the first letter to the last
    r = lambda lag: np.clip((f - f0 - lag - x * 20) / 16, 0, 1); q = r(0); q = q * q * (3 - 2 * q); b = (1 - q) * 9 * k
    soft = cv2.GaussianBlur(m, (0, 0), 7 * k + .1); core = soft * (1 - q) + m * q; al = core * q; glow = cv2.GaussianBlur(m * q, (0, 0), 26 * k) * .16; r2 = r(16); al2 = s * r2 * r2 * (3 - 2 * r2) * .80
    img = img + (1 - img) * glow[..., None] * np.array([1., .86, .66]); al = np.maximum(al * .96, al2)[..., None]; return np.clip(img * (1 - al) + np.array([.965, .95, .92]) * al, 0, 1)


def process(exr, f, tick=None, layers='air,rain,spray,splash,lens', film=True):
    from view import read
    e = read(exr, ('Combined', 'Mist', 'Depth')); img = np.maximum(e['Combined'], 0).copy(); H, W = img.shape[:2]; shot = mo.shot_of(f); t = f / mo.FPS; dt = mo.SHUTTER / mo.FPS / 2
    Z = cv2.medianBlur(np.minimum(e['Depth'], 2500.).astype(np.float32), 5); M = cv2.medianBlur((e['Mist'] * 250).astype(np.float32), 5)      # depth: one sample a pixel, exact; mist: soft edges, far only
    D = np.where((Z > 45) & (M > 30), np.where(M > 246, np.maximum(Z, 246), M), Z).astype(np.float32)
    cam, c0, c1 = Cam(t, shot, W, H), Cam(t - dt, shot, W, H), Cam(t + dt, shot, W, H); L = lamps(t); amb = np.array([.016, .019, .025]); sig = .0026
    De = wheel_depth(cam, D, t)                                                             # turning spokes make single depth samples unreliable; spray stays behind the wheel
    ev = {k: v * shot.get('mix', {}).get(k, 1.) for k, v in K.items()}
    if 'air' in layers:
        zs = np.r_[np.geomspace(.4, 400, 44), 2600.]; O = froxels(max(W // 8, 68), max(H // 8, 120), zs, cam.pos, cam.R, cam.f, W, H, L * np.r_[1, 1, 1, 1, [ev['air'] * 2.6] * 3], SKY * 0, sig, mo.car_x(t)); q = 1 / np.maximum(D, .1); b = [1 / cv2.GaussianBlur(q, (0, 0), s_ * H / 1920) for s_ in (2.4, 9., 26.)]; cc = cam.coc(b[1])      # fog edges follow the lens blur
        Da = np.where(cc > 18 * H / 1920, b[2], np.where(cc > 5 * H / 1920, b[1], b[0])).astype(np.float32); 
        q = (M > 246).astype(np.float32); s4 = (max(W // 4, 8), max(H // 4, 8)); g = 60 * H / 1920 / 1.0; w4 = cv2.resize(q, s4, interpolation=cv2.INTER_AREA); c4 = cv2.resize(np.minimum(img, .2) * q[..., None], s4, interpolation=cv2.INTER_AREA)
        w4, c4 = cv2.GaussianBlur(w4, (0, 0), g) + 1e-3, cv2.GaussianBlur(c4, (0, 0), g) + 1e-3 * SKY; sky = cv2.resize((c4 / w4[..., None]).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        apply_air(img, Da, O, zs, sig); img += sky * (1 - np.exp(-sig * Da))[..., None]                       # haze converges to the sky that is really behind it, so no halo round the palms
    if 'spray' in layers:
        img = spray_cloud(img, De, cam, t, L, amb, ev['mist'] * 5., .05 * ev['mist']**.5); P, v, r, _ = spray(t, 31, 130000); img = img + shoot(cam, c0, c1, De, P, v, r, L, amb * 2, ev['spray'] * 26., soft=.06, coc_max=40)
    if 'splash' in layers:
        P, v, r = splashes(cam, t, 5); img = img + shoot(cam, c0, c1, D, P, v, r, L, amb, ev['splash'] * 8., soft=.10, coc_max=24); P, v, r = body_splashes(t, 9); img = img + shoot(cam, c0, c1, D, P, v, r, L, amb, ev['splash'] * 8., soft=.03, coc_max=30)
    import time; T0 = time.time()
    if "rain" in layers:
        for box, n, a, b, sd in (((26., 18., 12.), 1300000, .0009, .0034, 1), ((90., 60., 26.), 1500000, .0018, .0036, 2)):
            P, v, r = rain(cam, t, sd, box, n, a, b); img = img + shoot(cam, c0, c1, D, P, v, r, L, amb, ev['rain'] * 4.6, soft=.4, coc_max=46)
    if 'lens' in layers and shot.get('drops', 0): img = lens_drops(img.astype(np.float32), f, SEED[shot['n']], shot['drops'])
    if not film: return img
    img = finish(img.astype(np.float32), f, shot); return title(img, f) if 'title' in layers else img


SEED = {s['n']: 40 + i for i, s in enumerate(mo.SHOTS)}
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('src'); ap.add_argument('frames'); ap.add_argument('--layers', default='air,rain,spray,splash,lens'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for p in a.frames.split(','):
        q = [int(v) for v in p.split(':')] if p not in mo.TESTS else [mo.TESTS[p]]
        for f in range(q[0], (q[1] if len(q) > 1 else q[0]) + 1):
            im = process(f'{a.src}/{f:04d}.exr', f, layers=a.layers); cv2.imwrite(f'{a.out}/{f:04d}.png', (im[..., ::-1] * 65535 + .5).astype(np.uint16)); print('post', f, flush=True)

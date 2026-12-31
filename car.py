"""BMW 435i M Sport coupe, F32 body (2015), built from mathematical surfaces only.

Metres. +x is the driving direction, +y the driver side (left), z up, ground at 0.
build() returns {part name: (mesh, material name)}.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline, BSpline
from scipy.ndimage import gaussian_filter1d
from geo import *

XF, XR = 1.405, -1.405          # axles
RT = 0.331                      # tyre radius
YF, YR = 0.774, 0.794           # wheel centre planes
NA, NV = 1700, 300

# ------------------------------------------------------------------ plan curve
PLAN = np.array([(2.190, 0), (2.186, .14), (2.167, .29), (2.132, .418), (2.088, .522), (2.040, .63), (1.975, .750), (1.895, .826), (1.79, .868), (1.636, .886),
                 (1.405, .895), (1.09, .902), (.454, .910), (-.18, .914), (-.82, .916), (-1.405, .917), (-1.66, .908), (-1.88, .878),
                 (-2.07, .828), (-2.21, .770), (-2.31, .690), (-2.38, .570), (-2.424, .420), (-2.448, .230), (-2.455, 0)])
_d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PLAN, axis=0), axis=1))]
_cx = CubicSpline(_d, PLAN[:, 0], bc_type=((1, 0), (1, 0)))
_cy = CubicSpline(_d, PLAN[:, 1], bc_type=((1, 1), (1, -1)))
_f = np.linspace(0, _d[-1], 8000)
_len = np.r_[0, np.cumsum(np.hypot(np.diff(_cx(_f)), np.diff(_cy(_f))))]
ALEN = _len[-1]
AG = np.linspace(0, ALEN, NA)
_u = np.interp(AG, _len, _f)
CX, CY = _cx(_u), _cy(_u)
TX, TY = _cx(_u, 1), _cy(_u, 1)
_n = np.hypot(TX, TY)
NX, NY = TY / _n, -TX / _n      # outward normal in plan


def a_of_x(x):
    return np.interp(-np.asarray(x, float), -CX, AG)


_ih, _ir = np.argmin(np.abs(CX - 1.1)), np.argmin(np.abs(CX + 1.3))


def a_front(y):
    return np.interp(y, CY[:_ih], AG[:_ih])


def a_rear(y):
    return np.interp(-np.asarray(y, float), -CY[_ir:], AG[_ir:])


# ------------------------------------------------------- vertical sections (z, inset) x 9 rows
S = [
    (0.0,            [(.165, .10), (.21, .03), (.28, .012), (.36, .010), (.44, .008), (.53, .000), (.62, .012), (.675, .055), (.725, .147)]),
    (a_front(.35),   [(.165, .10), (.21, .03), (.28, .010), (.36, .008), (.44, .006), (.53, .000), (.615, .014), (.670, .056), (.720, .132)]),
    (a_front(.62),   [(.165, .09), (.21, .025), (.28, .006), (.36, .004), (.44, .002), (.53, .000), (.605, .018), (.660, .055), (.712, .112)]),
    (a_of_x(1.86),   [(.17, .08), (.22, .02), (.30, .004), (.40, .000), (.50, .000), (.585, .006), (.652, .022), (.712, .055), (.768, .106)]),
    (a_of_x(1.61),   [(.17, .07), (.23, .02), (.32, .004), (.43, .000), (.54, .000), (.625, .004), (.690, .016), (.758, .052), (.825, .106)]),
    (a_of_x(1.405),  [(.17, .06), (.24, .02), (.34, .005), (.45, .000), (.56, .000), (.65, .003), (.718, .013), (.790, .050), (.851, .106)]),
    (a_of_x(.92),    [(.16, .07), (.23, .03), (.32, .022), (.44, .006), (.56, .000), (.665, .004), (.757, .016), (.822, .055), (.877, .110)]),
    (a_of_x(.50),    [(.158, .06), (.23, .03), (.32, .030), (.45, .008), (.58, .000), (.69, .005), (.792, .018), (.850, .055), (.899, .108)]),
    (a_of_x(-.30),   [(.158, .055), (.235, .03), (.325, .032), (.46, .010), (.60, .000), (.72, .006), (.839, .020), (.892, .058), (.931, .113)]),
    (a_of_x(-1.0),   [(.16, .05), (.24, .02), (.33, .018), (.47, .004), (.61, .000), (.735, .004), (.869, .018), (.925, .060), (.962, .122)]),
    (a_of_x(-1.405), [(.18, .04), (.26, .01), (.35, .002), (.48, .000), (.62, .000), (.75, .003), (.884, .020), (.940, .070), (.979, .147)]),
    (a_of_x(-1.75),  [(.235, .04), (.30, .012), (.38, .002), (.49, .000), (.61, .000), (.74, .010), (.891, .035), (.955, .100), (.997, .200)]),
    (a_of_x(-2.05),  [(.25, .05), (.31, .015), (.39, .003), (.49, .000), (.60, .003), (.73, .038), (.885, .055), (.963, .100), (1.003, .195)]),
    (a_rear(.62),    [(.265, .10), (.32, .035), (.385, .008), (.48, .000), (.59, .010), (.70, .080), (.850, .096), (.968, .090), (1.005, .140)]),
    (a_rear(.35),    [(.27, .13), (.325, .050), (.385, .010), (.48, .000), (.59, .012), (.70, .098), (.845, .115), (.975, .090), (1.015, .112)]),
    (ALEN,           [(.27, .13), (.325, .055), (.385, .010), (.48, .000), (.59, .012), (.70, .100), (.840, .118), (.978, .090), (1.020, .104)]),
]
_ka = np.array([s[0] for s in S])
_kz = np.array([[p[0] for p in s[1]] for s in S])
_ki = np.array([[p[1] for p in s[1]] for s in S])


def _along(K):
    out = PchipInterpolator(_ka, K, axis=0)(AG)
    return gaussian_filter1d(out, .09 / (ALEN / NA), axis=0, mode='reflect')


ZR, IR = _along(_kz), _along(_ki)
# B-spline basis across the rows, control weights sharpen the character row
_deg, _K = 3, 9
_kn = np.r_[[0] * _deg, np.linspace(0, 1, _K - _deg + 1), [1] * _deg]
VG = np.linspace(0, 1, NV)
BAS = np.stack([BSpline(_kn, np.eye(_K)[k], _deg)(VG) for k in range(_K)], 1)
BAS[-1] = np.eye(_K)[-1]
V6 = VG[np.argmax(BAS[:, 6])]
IV6 = np.argmax(BAS[:, 6])
WZ, WI = ZR @ BAS.T, IR @ BAS.T           # (NA, NV)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


XX = CX[:, None]
_side = np.where(AG < ALEN / 2, 1, 1)[:, None]
VV = VG[None, :]
# crisp character line through the handles, shallow flute under it, rocker crease
_dv = (WZ - WZ[:, IV6:IV6 + 1])
amp = .0080 * sstep(1.45, .85, XX) * sstep(-2.20, -2.02, XX)
bulge = amp * np.exp(-np.abs(_dv) / .020)
bulge -= .0055 * sstep(1.0, .5, XX) * sstep(-1.60, -1.25, XX) * np.exp(-((WZ - .70) / .06)**2)
bulge -= .010 * sstep(.95, .70, XX) * sstep(-1.0, -.70, XX) * np.exp(-((WZ - .345) / .030)**2)
# licence plate recess
_yr = CY[:, None]
_rear = (CX < -2.2)[:, None]
bulge -= _rear * .024 * sstep(.318, .292, np.abs(_yr) + .25 * (.86 - WZ)) * sstep(.668, .686, WZ) * sstep(.866, .848, WZ)


# ---- M Sport bumper sculpting, as depth fields over the wrap
def _ap(pts, rear=False):
    f = a_rear if rear else a_front
    return np.array([(float(a_of_x(p[1])), p[2]) if p[0] == 'x' else (float(f(p[0])), p[1]) for p in pts])


CUT_S = round_poly(_ap([(.462, .218), (.548, .352), (.665, .392), ('x', 1.955, .418), ('x', 1.872, .424), ('x', 1.862, .250), (.735, .216)]), [.018, .05, .10, .05, .035, .05, .06])
CUT_C = round_poly(np.array([(-.452, .392), (.452, .392), (.384, .203), (-.384, .203)]), .024)
KIDNEY = round_poly(_ap([(.024, .502), (.016, .667), (.418, .667), (.436, .625), (.405, .560), (.325, .502)]), [.03, .03, .035, .045, .09, .07])
DIFFUSER = round_poly(_ap([(.02, .452), (.40, .452), (.735, .458), (.700, .380), (.655, .20), (.02, .20)], True), [.0, .02, .02, .05, .01, .0])
SIN, CIN = .026, .017           # painted return before the black opening starts
_fr = AG < float(a_of_x(1.45))
_A, _Z, _X, _Y = np.broadcast_to(AG[:, None], WZ.shape)[_fr], WZ[_fr], np.broadcast_to(XX, WZ.shape)[_fr], np.broadcast_to(CY[:, None], WZ.shape)[_fr]
_sd = lambda P: sdf(_A.ravel(), _Z.ravel(), P).reshape(_A.shape)
_s, _c, _k = _sd(CUT_S), _sd(CUT_C), _sd(KIDNEY)
_open = sstep(-.002, .02, np.minimum(_s, _c))
b_ = -.046 * sstep(0, .030, -_s) + .0035 * np.exp(-((_s - .006) / .012)**2) - .030 * sstep(0, .020, -_c)
b_ += .0085 * sstep(.050, .004, _k)                                                                    # collar the kidneys sit in
b_ += .0065 * np.exp(-((_Z - .466 - .085 * (_Y / .75)**2) / .017)**2) * _open * sstep(1.60, 1.80, _X)     # crease under the grille, rising to the lamp
b_ -= .0060 * np.exp(-((_Z - .425 - .060 * (_Y / .75)**2) / .024)**2) * _open * sstep(1.60, 1.80, _X)
b_ += .013 * np.exp(-((_Z - .212) / .0085)**2) * sstep(.40, .47, _Y) * sstep(1.84, 1.92, _X)              # blade below the side intake
bulge[_fr] += b_
_ra = AG > float(a_of_x(-1.95))
_A, _Z, _Y = np.broadcast_to(AG[:, None], WZ.shape)[_ra], WZ[_ra], np.broadcast_to(CY[:, None], WZ.shape)[_ra]
bulge[_ra] += -.013 * sstep(0, .012, -_sd(DIFFUSER)) + .0060 * np.exp(-((_Z - .592 - .03 * (_Y / .8)**2) / .015)**2) - .004 * np.exp(-((_Z - .545) / .03)**2)
for _xc in (XF, XR):            # flared arch lips
    bulge += .0065 * sstep(.455, .376, np.hypot((XX - _xc) * .985, WZ - RT - .004)) * (CY[:, None] > .6)
# bumper shoulder on the tail
WI = WI - bulge
WALL = np.stack([CX[:, None] - NX[:, None] * WI, CY[:, None] - NY[:, None] * WI, WZ], -1)
TEDGE = WALL[:, -1]                       # top edge: hood line, belt, trunk line


def surf(a, z, off=0.0):
    """Point and normal on the wrap for arc length a and height z, pushed out by off."""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
    sh = a.shape
    a, z = np.clip(np.abs(a.ravel()), 0, ALEN), z.ravel()
    fi = np.clip(a / ALEN * (NA - 1), 0, NA - 1.001)
    i = fi.astype(int)
    w = (fi - i)[:, None]
    zc = WZ[i] * (1 - w) + WZ[i + 1] * w
    k = np.clip((zc < z[:, None]).sum(1) - 1, 0, NV - 2)
    r = np.arange(len(a))
    t = np.clip((z - zc[r, k]) / (zc[r, k + 1] - zc[r, k]), 0, 1)[:, None]

    def smp(G):
        c = G[i] * (1 - w[:, :, None]) + G[i + 1] * w[:, :, None]
        return c[r, k] * (1 - t) + c[r, k + 1] * t

    p, n = smp(WALL), unit(smp(WNORM))
    off = np.broadcast_to(off, sh).ravel()[:, None]
    return (p + n * off).reshape(*sh, 3), n.reshape(*sh, 3)


_wm = grid(WALL, {'a': np.repeat(AG[:, None], NV, 1), 'v': np.repeat(VG[None], NA, 0)}, flip=False)
if (_wm.A['n'][(NA // 2) * NV + NV // 2] * [0, 1, 0]).sum() < 0:
    _wm.F = _wm.F[:, ::-1]
    _wm.A['n'] = -_wm.A['n']
WNORM = _wm.A['n'].reshape(NA, NV, 3)
# symmetric normals at both ends
WNORM[0, :, 1] = WNORM[-1, :, 1] = 0

# ------------------------------------------------------------------ top edge helpers
ICF = np.argmin(np.abs(TEDGE[:NA // 2, 0] - 1.86))
ICW = np.argmin(np.abs(TEDGE[:, 0] - .765) + (np.arange(NA) > NA // 2) * 9)
_tz_f = lambda x: np.interp(-x, -TEDGE[:NA // 2, 0], TEDGE[:NA // 2, 2])
_ty_f = lambda x: np.interp(-x, -TEDGE[:NA // 2, 0], TEDGE[:NA // 2, 1])
_tz = lambda x: np.interp(-x, -TEDGE[:, 0], TEDGE[:, 2])
_ty = lambda x: np.interp(-x, -TEDGE[:, 0], TEDGE[:, 1])

# centre line silhouette, front to back
ZC = PchipInterpolator(*np.array([(-2.42, 1.016), (-2.359, 1.022), (-2.156, 1.038), (-1.99, 1.056), (-1.866, 1.094), (-1.634, 1.177), (-1.402, 1.253), (-1.199, 1.309),
                                  (-.938, 1.360), (-.706, 1.385), (-.474, 1.392), (-.184, 1.380), (-.010, 1.356), (.106, 1.326), (.222, 1.281), (.454, 1.181), (.686, 1.057), (.90, .936)]).T)
HZ = PchipInterpolator(*np.array([(.80, .977), (1.034, .974), (1.266, .960), (1.40, .940), (1.614, .891), (1.846, .816), (1.962, .769), (2.046, .725)]).T)


def coons(front, side, back, mid, nu, nv):
    """front/back run centre->side (nv points), mid/side run front->back (nu points); xy only."""
    u = np.linspace(0, 1, nu)[:, None, None]
    v = np.linspace(0, 1, nv)[None, :, None]
    return ((1 - u) * front[None] + u * back[None] + (1 - v) * mid[:, None] + v * side[:, None]
            - (1 - u) * (1 - v) * front[0] - (1 - u) * v * front[-1] - u * (1 - v) * back[0] - u * v * back[-1])


def _rs(P, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, d[-1], n), d, P[:, k]) for k in range(P.shape[1])], 1)


COWL_B = .11        # windshield base bow


def hood():
    nu, nv = 420, 240
    fr = _rs(TEDGE[:ICF + 1, :2], nv)
    sd = _rs(TEDGE[ICF:ICW + 1, :2], nu)
    yb = np.linspace(0, sd[-1, 1], nv)
    bk = np.stack([sd[-1, 0] + (COWL_B - .035) * (1 - (yb / yb[-1])**2), yb], 1)
    md = np.stack([np.linspace(fr[0, 0], bk[0, 0], nu), np.zeros(nu)], 1)
    XY = coons(fr, sd, bk, md, nu, nv)
    x, y = XY[..., 0], XY[..., 1]
    t = np.clip(y / np.maximum(_ty_f(x), 1e-4), 0, 1)
    t[:, -1] = 1
    t[0] = 1
    zc, zt = HZ(np.clip(x, .80, 2.046)), _tz_f(x)
    z = zc - (zc - zt) * (.42 * t**2 + .58 * t**6)
    yl = .16 + (.52 - .16) * np.clip((2.04 - x) / 1.22, 0, 1)**.9
    fade = sstep(2.03, 1.82, x)
    z += fade * .011 * (1 - sstep(-.012, .055, y - yl))
    z += fade * .004 * np.exp(-np.abs(y - yl - .055) / .02) * -1
    P = np.stack([x, y, z], -1)
    m = grid(P, {'h': t})
    if m.A['n'][:, 2].mean() < 0:
        m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
    return m


def trunk():
    nu, nv = 200, 220
    ib = np.argmin(np.abs(TEDGE[:, 0] + 1.90) + (np.arange(NA) < NA // 2) * 9)
    ic = np.argmin(np.abs(TEDGE[:, 0] + 2.20) + (np.arange(NA) < NA // 2) * 9)
    sd = _rs(TEDGE[ib:ic + 1, :2], nu)
    bk = _rs(TEDGE[ic:, :2][::-1], nv)
    yf = np.linspace(0, sd[0, 1], nv)
    fr = np.stack([sd[0, 0] - .10 * (1 - (yf / yf[-1])**2), yf], 1)
    md = np.stack([np.linspace(fr[0, 0], bk[0, 0], nu), np.zeros(nu)], 1)
    XY = coons(fr, sd, bk, md, nu, nv)
    x, y = XY[..., 0], XY[..., 1]
    ty = np.interp(-x, -TEDGE[NA // 2:, 0], TEDGE[NA // 2:, 1])
    tz = np.interp(-x, -TEDGE[NA // 2:, 0], TEDGE[NA // 2:, 2])
    t = np.clip(y / np.maximum(ty, 1e-4), 0, 1)
    t[:, -1] = 1
    t[-1] = 1
    zc = ZC(np.clip(x, -2.40, -1.88))
    z = zc - (zc - tz) * (.5 * t**2 + .5 * t**5)
    z += .010 * np.exp(-((x - bk[0, 0] - .012) / .03)**2) * (1 - t**8) * 0
    P = np.stack([x, y, z], -1)
    m = grid(P)
    if m.A['n'][:, 2].mean() < 0:
        m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
    return m


# ------------------------------------------------------------------ greenhouse
_rail = np.array([(.80, .905, .785), (.744, .930, .768), (.57, 1.000, .742), (.454, 1.076, .712), (.222, 1.222, .640), (.10, 1.279, .612), (-.01, 1.3137, .593), (-.30, 1.344, .573), (-.474, 1.344, .571),
                  (-.65, 1.328, .573), (-.822, 1.302, .580), (-1.17, 1.221, .612), (-1.402, 1.130, .650), (-1.634, 1.052, .668), (-1.90, 1.012, .652)])[::-1]
RZ, RY = CubicSpline(_rail[:, 0], _rail[:, 1]), CubicSpline(_rail[:, 0], _rail[:, 2])
X0, X1 = .760, -1.895


def bow(x):
    return COWL_B * sstep(-.35, .78, x) - .09 * sstep(-.8, -1.90, x)


def greenhouse():
    nx, nq = 760, 330
    xs = np.linspace(X0, X1, nx)
    P = np.empty((nx, nq, 3))
    Q = np.empty((nx, nq))
    for i, x in enumerate(xs):
        yr, zr = float(RY(x)), float(RZ(x))
        yb, zb = float(_ty(x)), float(_tz(x))
        zr = max(zr, zb + .004)
        yr = min(yr, yb - .003)
        y = np.linspace(0, 1, 160)
        xc = x + bow(x)
        zc = max(float(ZC(np.clip(xc, -2.05, .895))), zr + .001)
        crown = np.stack([x + bow(x) * (1 - y**2), y * yr, zr + (zc - zr) * (1 - (.55 * y**2 + .45 * y**4))], 1)
        t = np.linspace(0, 1, 120)[1:]
        h = np.hypot(yb - yr, zb - zr)
        blg = .045 * h * np.sin(np.pi * t)
        sidep = np.stack([np.full_like(t, x), yr + (yb - yr) * t + blg, zr + (zb - zr) * t], 1)
        c = np.vstack([crown, sidep])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        L, Lr = d[-1], d[159]
        # half the samples on each side of the rail
        q = np.r_[np.linspace(0, Lr, nq // 2, endpoint=False), np.linspace(Lr, L, nq - nq // 2)]
        fine = np.linspace(-L * .0, L, 1200)
        fc = np.stack([np.interp(fine, d, c[:, k]) for k in range(3)], 1)
        sg = (.022 + .020 * sstep(.25, -.2, x) * sstep(-1.75, -1.2, x)) / (L / 1200)
        # pad: mirrored across the centre, linear at the belt
        pad = 260
        left = fc[1:pad + 1][::-1] * [1, -1, 1]
        right = 2 * fc[-1] - fc[-pad - 1:-1][::-1]
        sm = gaussian_filter1d(np.vstack([left, fc, right]), sg, axis=0)[pad:-pad]
        P[i] = np.stack([np.interp(q, fine, sm[:, k]) for k in range(3)], 1)
        P[i, 0, 1] = 0
        Q[i] = q / Lr
        P[i, -1] = [x, yb, zb]
    P = np.stack([gaussian_filter1d(P[..., k], 6, axis=0, mode='nearest') for k in range(3)], -1)
    # keep the belt edge exactly on the body
    e = np.stack([xs, _ty(xs), _tz(xs)], 1)
    w = np.linspace(0, 1, nq)[None, :, None]**10
    P = P + (e[:, None] - P[:, -1:]) * w
    m = grid(P, {'q': Q, 'xs': np.repeat(xs[:, None], nq, 1)})
    if m.A['n'][:, 2].mean() < 0:
        m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
    return m


# ------------------------------------------------------------------ outlines in side view (x, z)
def pz(px, py):
    return np.stack([XF - (np.asarray(px, float) - 176) * .0058, (330 - np.asarray(py, float)) * .0058], -1)


DLO = smooth_poly(pz(*np.array([(302, 176), (320, 162), (340, 148.5), (360, 135.5), (380, 123), (400, 113), (420, 106.5), (440, 103), (470, 101), (500, 101), (530, 103), (560, 108), (590, 114.5), (620, 123),
                                (645, 133), (661, 140), (668.5, 146), (666, 153), (657, 159), (646, 162.6), (600, 165), (500, 169.3), (400, 173.3), (330, 175.6)]).T), n=16)
DOOR_F = smooth_poly(pz(*np.array([(303, 172), (289, 187), (281.5, 210), (280, 240), (281, 265), (284, 284)]).T), closed=False)
DOOR_M = smooth_poly(pz(*np.array([(514, 165), (521, 175), (526, 191), (522.5, 212), (513, 240), (503, 265), (497, 279), (400, 281.3), (284, 284)]).T), closed=False)
SILL = pz(*np.array([(238, 285), (284, 284), (400, 281.3), (497, 279), (592, 276.5)]).T)


def fz(pts, rear=False):
    """Outline given as (y, z) for front/rear facing points or ('x', x, z) for side facing."""
    out = []
    for p in pts:
        if p[0] == 'x':
            out.append((float(a_of_x(p[1])), p[2]))
        else:
            out.append((float(a_rear(p[0]) if rear else a_front(p[0])), p[1]))
    return np.array(out)


HEADL = smooth_poly(fz([(.444, .634), (.52, .656), (.62, .673), (.72, .689), ('x', 1.95, .702), ('x', 1.84, .712), ('x', 1.700, .711), ('x', 1.757, .655), ('x', 1.84, .602), ('x', 1.93, .568),
                        (.72, .549), (.60, .541), (.53, .553), (.48, .590), (.446, .607)]), n=14)
TAIL = smooth_poly(fz([('x', -2.005, .866), ('x', -2.05, .908), ('x', -2.15, .925), (.72, .926), (.60, .916), (.50, .886), (.42, .868), (.325, .860), (.345, .815), (.385, .768), (.45, .751), (.60, .747),
                       (.74, .748), ('x', -2.18, .756), ('x', -2.09, .782), ('x', -2.03, .824)], True), n=14)
REFL = round_poly(fz([(.46, .418), (.47, .436), (.70, .442), (.71, .426)], True), .006)
TRUNK_CUT = np.vstack([smooth_poly(fz([(.588, 1.2), (.585, .95), (.560, .78), (.515, .672), (.42, .630), (.25, .626)], True), closed=False), [(ALEN + .2, .626)]])
BUMP_R = smooth_poly(fz([('x', -1.63, .632), ('x', -1.866, .660), ('x', -2.01, .702), ('x', -2.11, .760)], True), closed=False)
BUMP_F = smooth_poly(fz([('x', 1.54, .665), ('x', 1.62, .692), ('x', 1.705, .708)]), closed=False)
_g = pz(*np.array([(251.5, 229), (257, 223.5), (275, 223), (275, 229.5), (263, 231), (261, 240), (268, 257), (262, 256.5), (252.5, 241)]).T)
GILL = round_poly(np.stack([a_of_x(_g[:, 0]), _g[:, 1]], 1), .012)


def handle_poly(xc, zc):
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    return np.stack([a_of_x(xc) + .108 * np.sign(np.cos(t)) * np.abs(np.cos(t))**.9, zc + .040 * np.sin(t) + .004 * np.cos(t)], 1)


HANDLES = [(-.428, .843)]
GAP = .0021


def lamp_line(poly2, off, n=80):
    p = resample(smooth_poly(poly2, closed=False), .006)
    return surf(p[:, 0], p[:, 1], off)


# ------------------------------------------------------------------ assembly
def arch_r(V, xc):
    """Distance measure of the wheel opening: round above the axle, running almost straight down into the sill below it."""
    z = V[:, 2] - RT - .004
    return np.hypot((V[:, 0] - xc) * .985, np.where(z > 0, z, z * .42))


def wall_parts():
    m = M(_wm.V, _wm.F, dict(_wm.A))
    out = {}
    xz = lambda m: (m.V[:, 0], m.V[:, 2])
    az = lambda m: (m.A['a'], m.V[:, 2])
    side_only = lambda m, d: np.where(np.abs(m.V[:, 1]) > .6, d, 9.)

    # wheel arches
    for xc, r in ((XF, .372), (XR, .372)):
        f = arch_r(m.V, xc) - r
        f = np.where(m.V[:, 1] > .5, f, 9.)
        m = cut(m, f)
        keep = face_mean(m, np.where(m.V[:, 1] > .5, arch_r(m.V, xc) - r, 9.)) > 0
        m = m.sub(keep)
    regions = {}

    def region(name, fn):
        nonlocal m
        f = fn(m)
        m = cut(m, f)
        inside = face_mean(m, fn(m)) < 0
        regions[name] = m.sub(inside)
        m = m.sub(~inside)

    region('headlight', lambda m: sdf(*az(m), HEADL))
    region('kidney', lambda m: sdf(*az(m), KIDNEY))
    region('intake_c', lambda m: sdf(*az(m), CUT_C) + CIN)
    region('intake_s', lambda m: sdf(*az(m), CUT_S) + SIN)
    region('refl', lambda m: sdf(*az(m), REFL))
    region('gill', lambda m: sdf(*az(m), GILL))
    for i, h in enumerate(HANDLES):
        region(f'cup{i}', lambda m: sdf(*az(m), handle_poly(*h)))

    # shut lines (also cut the tail lamp where the trunk lid splits it)
    def gaps(m):
        a, z = az(m)
        x = m.V[:, 0]
        s = [side_only(m, sdf(x, z, DOOR_F, False)), side_only(m, sdf(x, z, DOOR_M, False))]
        s.append(sdf(a, z, TRUNK_CUT, False))
        s.append(np.where(x < -1.55, sdf(a, z, BUMP_R, False), 9.))
        s.append(np.where(x > 1.5, sdf(a, z, BUMP_F, False), 9.))
        return np.min(s, 0)

    def sill(m):
        return np.where((np.abs(m.V[:, 0]) < 1.12), sdf(m.V[:, 0], m.V[:, 2], SILL, False), 9.)

    def apply_gap(m, fn, w=GAP):
        m = refine(m, face_mean(m, fn(m)) < .011, 2)
        for lv in (.0065, w):
            m = cut(m, fn(m) - lv)
        d = fn(m)
        fd = face_mean(m, d)
        strip = m.sub(fd < w)
        # roll the panel edges into the gap
        k = sstep(.0065, w, d)
        if k.max() > 0:
            e = 1e-3
            m2 = M(m.V, m.F, m.A)
            g = np.zeros_like(m.V)
            for ax in range(3):
                q = M(m.V.copy(), m.F, dict(m.A))
                q.V[:, ax] += e
                if ax == 0:
                    pass
                q.A = dict(m.A)
                if ax != 2:
                    q.A['a'] = m.A['a'] + e * _dadx(m, ax)
                g[:, ax] = (fn(q) - d) / e
            m.A['n'] = unit(m.A['n'] - unit(g) * (k * 1.1)[:, None])
        body = m.sub(fd >= w)
        return body, strip

    def _dadx(m, ax):
        i = np.clip((m.A['a'] / ALEN * (NA - 1)).astype(int), 0, NA - 1)
        t = np.stack([TX / _n, TY / _n], 1)[i]
        return t[:, ax]

    m, strip = apply_gap(m, gaps)
    m, strip2 = apply_gap(m, sill, .0016)
    region('tail', lambda m: sdf(*az(m), TAIL))
    st = join([strip, strip2])
    out['gaps'] = (join([recess(strip, .012), recess(strip2, .010)]), 'black')
    # lower black skirts: front lip and rear diffuser
    f = lambda m: np.where((m.V[:, 0] < -1.9), np.where(m.A['a'] > ALEN - .05, np.minimum(sdf(*az(m), DIFFUSER), m.V[:, 2] - .452), sdf(*az(m), DIFFUSER)), 9.)
    m = refine(m, np.abs(face_mean(m, f(m))) < .01)
    m = cut(m, f(m))
    sel = face_mean(m, f(m)) < 0
    out['diffuser'] = (m.sub(sel), 'plastic')
    m = m.sub(~sel)
    out['wall'] = (m, 'paint')
    # arch lips
    E = boundary(m)
    r = np.minimum(np.abs(arch_r(m.V, XF) - .372), np.abs(arch_r(m.V, XR) - .372))
    e = E[(r[E] < .002).all(1) & (m.V[E][:, :, 1] > .5).all(1)]
    p0, p1 = m.V[e[:, 0]], m.V[e[:, 1]]
    for d, nm, mat in ((.018, 'lip', 'paint'),):
        q0, q1 = p0 - [0, d, 0], p1 - [0, d, 0]
        k = np.arange(len(e))
        n = len(e)
        N = np.stack([-(p0[:, 0] - np.where(p0[:, 0] > 0, XF, XR)), 0 * k, -(p0[:, 2] - RT)], 1)
        out[nm] = (M(np.vstack([p0, p1, q1, q0]), np.vstack([np.stack([k, k + n, k + 2 * n], 1), np.stack([k, k + 2 * n, k + 3 * n], 1)]), {'n': np.tile(unit(N), (4, 1))}), mat)
    return out, regions


def rev(c, n, prof, seg=96):
    """Revolve (radius, axial) around n at c."""
    n = unit(np.asarray(n, float)); tx = unit(np.cross([0, 0, 1], n)); tz = np.cross(n, tx)
    t = np.linspace(0, 2 * np.pi, seg + 1); pr = np.asarray(prof, float)
    G = c + pr[:, None, 0:1] * (np.cos(t)[None, :, None] * tx + np.sin(t)[None, :, None] * tz) + pr[:, None, 1:2] * n
    g = grid(G)
    a = (pr[:-1] + pr[1:]) / 2; d = np.diff(pr, axis=0)
    if (g.A['n'] @ n).sum() < 0:
        g.F, g.A['n'] = g.F[:, ::-1], -g.A['n']
    return g


def headlamp(hl):
    """Bi-LED headlamp internals: two corona light guides, projectors behind glass, brow guide over single LEDs, turn signal prisms."""
    P = {k: [] for k in ('rings', 'bezel', 'cone', 'lens', 'beam', 'holder', 'brow', 'chips', 'cups', 'fins', 'amber', 'shelf')}
    for yc, zc, r in ((.602, .601, .047), (.728, .620, .053)):
        a0 = float(a_front(yc))
        c, nc = surf(a0, zc, -.026)
        nc = unit(nc * [1, 1, 0] + [1.1, 0, 0]); tx = unit(np.cross([0, 0, 1], nc)); up = np.cross(nc, tx)
        th = np.linspace(0, 2 * np.pi, 160, endpoint=False)
        fl = lambda q: (q * np.cos(th), np.maximum(q * np.sin(th), -.86 * q))                             # flat bottom, as on the LED lamp
        for q, w, dp, nm in ((r, .0052, .0048, 'rings'), (r + .0085, .0032, .0060, 'bezel'), (r - .0085, .0030, .0040, 'bezel')):
            x, y = fl(q)
            P[nm].append(tube(c + np.outer(x, tx) + np.outer(y, up), nc, w, dp, closed=True, n=16, power=2.6))
        rl = .0275
        # stepped cone down to the lens
        s = np.linspace(0, 1, 60); st = np.floor(s * 7) / 7 + np.clip((s * 7 % 1) * 1.0 - .55, 0, .45) / .45 / 7
        P['cone'].append(rev(c, nc, np.stack([(r - .010) * .985 * (1 - st) + (rl + .006) * st, -.001 - .026 * s], 1)))
        P['holder'].append(rev(c, nc, [(rl + .0065, -.027), (rl + .006, -.021), (rl + .0035, -.0195), (rl + .001, -.021), (rl + .001, -.030)]))
        ph = np.linspace(0, 1, 26); R = .034
        front = np.stack([rl * ph, -.022 + np.sqrt(R**2 - (rl * ph)**2) - R + .0125], 1)
        P['lens'].append(rev(c, nc, np.vstack([front, [(rl, -.029)]])))
        bk = rev(c, nc, [(1e-4, -.0292), (rl * .5, -.0292), (rl, -.029)]); bk.F, bk.A['n'] = bk.F[:, ::-1], -bk.A['n']; P['lens'].append(bk)
        # light source: the reflector field behind the lens; its gradient and cut-off live in the material
        P['beam'].append(rev(c - nc * .034, nc, [(rl * .98, 0.), (rl * .5, -.0005), (1e-4, -.0008)], 48))
        P['cone'].append(rev(c, nc, [(rl + .004, -.029), (.024, -.052), (.0, -.054)]))
    s = smooth_poly(fz([(.490, .634), (.62, .660), (.72, .677), ('x', 1.94, .691), ('x', 1.84, .701), ('x', 1.752, .701)]), closed=False)
    s = resample(s, .004)
    p, n = surf(*s.T, -.012); P['brow'].append(tube(p, n, .0042, .0050, n=14, taper=True, power=2.6))
    p, n = surf(s[:, 0], s[:, 1] - .0085, -.015); P['shelf'].append(tube(p, n, .0022, .0100, n=10, taper=True, power=3.4))
    k = np.linspace(8, len(s) - 14, 15).astype(int)
    p, n = surf(s[k, 0], s[k, 1] - .0150, -.030)
    for q, m in zip(p, n):
        m = unit(m * [1, 1, 0] + [.6, 0, 0])
        P['cups'].append(rev(q, m, [(.0062, .004), (.0052, .003), (.0024, -.003), (.0, -.0032)], 24))
        P['chips'].append(rev(q, m, [(.0017, -.0024), (.0012, -.0016), (1e-4, -.0014)], 14))
    # lamellae towards the grille, prisms at the outer corner
    for z in (.584, .597, .610, .623):
        a = np.linspace(float(a_front(.452)), float(a_front(.548)), 30); ok = sdf(a, np.full(30, z), HEADL) < -.004
        if ok.sum() > 4:
            p, n = surf(a[ok], np.full(ok.sum(), z), -.022); P['fins'].append(tube(p, n, .0013, .012, n=10, taper=True, power=3))
    for x in np.arange(1.742, 1.885, .0062):
        z = np.linspace(.56, .705, 60); a = np.full(60, float(a_of_x(x))); ok = (sdf(a, z, HEADL) < -.010) & (z < .682)
        if ok.sum() > 6:
            p, n = surf(a[ok], z[ok], -.020); P['amber'].append(tube(p, n, .0030, .0034, n=10, taper=True))
    mats = dict(rings='led_white', bezel='chrome', cone='chrome_dark', lens='lens', beam='led_beam', holder='chrome', brow='led_brow', chips='led_chip', cups='chrome', fins='chrome_dark', amber='amber', shelf='lamp_house')
    return {k: (join(v), mats[k]) for k, v in P.items() if v}


def loops(m, close=.0):
    """Ordered boundary polylines of a mesh: list of (points, normals, closed)."""
    E = boundary(m); nx = {}
    for a, b in E:
        nx.setdefault(int(a), []).append(int(b))
    ends = {int(b) for b in E[:, 1]}; out = []
    starts = [a for a in nx if a not in ends] + list(nx)
    for s in starts:
        if not nx.get(s):
            continue
        p = [s]
        while nx.get(p[-1]):
            p.append(nx[p[-1]].pop())
            if p[-1] == s:
                break
        cl = p[-1] == s
        out.append((m.V[p[:-1] if cl else p], m.A['n'][p[:-1] if cl else p], cl))
    return out


def seal(m, ru, rv, off=0., drop=lambda p: np.zeros(len(p), bool), minlen=.25):
    """Rubber or trim bead along the outline of a panel."""
    out = []
    for p, n, cl in loops(m):
        d = drop(p)
        if d.any():
            if cl:
                k = int(np.argmax(d)); p, n, d = np.roll(p, -k, 0), np.roll(n, -k, 0), np.roll(d, -k)
            p, n, cl = p[~d], n[~d], False
        if len(p) < 5 or np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < minlen:
            continue
        q = resample(np.hstack([np.vstack([p, p[:1]]) if cl else p, np.vstack([n, n[:1]]) if cl else n]), .008)
        q = gaussian_filter1d(q[:-1] if cl else q, 1.2, axis=0, mode='wrap' if cl else 'nearest')
        n = unit(q[:, 3:]); out.append(tube(q[:, :3] + n * off, n, ru, rv, closed=cl, n=10, power=2.6))
    return join(out) if out else None


def thick(m, t):
    """Pane with two faces, t apart; the edge is hidden by the seal."""
    return join([m, M(m.V - m.A['n'] * t, m.F[:, ::-1], {'n': -m.A['n']})])


def join_keep(m):
    return m


class Screen:
    """Windscreen surface as a function of (x, y), used by wipers."""
    def __init__(s, g):
        from scipy.interpolate import LinearNDInterpolator
        k = (g.A['xs'] > .02) & (g.A['q'] < 1.02); k &= np.random.default_rng(0).random(len(k)) < .12
        v, n = g.V[k], g.A['n'][k]; v, n = np.vstack([v, v * [1, -1, 1]]), np.vstack([n, n * [1, -1, 1]])
        s.f = LinearNDInterpolator(v[:, :2], np.hstack([v[:, 2:], n]))

    def __call__(s, y, w):
        """y across, w metres up the glass from the cowl."""
        x = .835 - .10 * (y / .62)**2 - .895 * w
        r = s.f(np.stack([x, y], -1)); ok = np.isfinite(r[..., 0])
        r = np.where(ok[..., None], r, 0)
        return np.stack([x, y, r[..., 0]], -1), unit(r[..., 1:] + 1e-9), ok


WIPERS = (dict(y=.36, w=-.015, L=.60, rest=177, up=88), dict(y=-.24, w=-.015, L=.48, rest=176, up=84))


def wipers(scr, phase):
    """Blade and arm meshes; phase 0 parked, 1 fully swept."""
    bl, ar = [], []
    for d in WIPERS:
        th = np.deg2rad(d['rest'] + (d['up'] - d['rest']) * phase)
        u = np.array([np.cos(th), np.sin(th)]); o = np.array([d['y'], d['w']])
        t = np.linspace(d['L'] * .18, d['L'] * 1.0, 60)[:, None]; q = o + u * t + np.array([-u[1], u[0]]) * .02
        p, n, ok = scr(q[:, 0], q[:, 1])
        if ok.sum() > 8:
            bl += [tube(p[ok] + n[ok] * .006, n[ok], .0022, .0065, n=10, taper=True, power=3), tube(p[ok] + n[ok] * .014, n[ok], .0075, .0045, n=12, taper=True, power=3)]
        t = np.linspace(.0, d['L'] * .60, 40)[:, None]; q = o + u * t + np.array([-u[1], u[0]]) * .02 * (t / t[-1])
        p, n, ok = scr(q[:, 0], np.maximum(q[:, 1], -.012))
        h = .020 + .014 * np.sin(np.pi * np.linspace(0, 1, 40))
        if ok.sum() > 8:
            ar.append(tube(p[ok] + n[ok] * h[ok, None], n[ok], .0085, .0040, n=12, taper=True, power=3))
    return join(bl), join(ar)


def build():
    parts = {}

    def add(name, mesh, mat, mirror=True):
        if mirror:
            mesh = join([mesh, mesh.mirror()])
        parts[name] = (mesh, mat)

    wp, reg = wall_parts()
    for k, (m, mat) in wp.items():
        add(k, m, mat)

    # --- hood: carbon fibre
    h = hood()
    d = lambda m: (1 - m.A['h']) * .7 + 0
    add('hood', h, 'carbon')
    add('trunk', trunk(), 'paint')
    # dark channel under the hood and trunk edge
    for nm, (i0, i1) in {'chan_f': (0, ICW + 1), 'chan_r': (np.argmin(np.abs(TEDGE[:, 0] + 1.95) + (np.arange(NA) < NA // 2) * 9), NA)}.items():
        e = TEDGE[i0:i1] + [0, 0, .0008]
        add(nm, tube(e, [0, 0, 1], .0032, .0022, n=8), 'black')

    # --- greenhouse
    g = greenhouse()
    parts['_screen'] = Screen(g)
    # blend normals across the C-pillar shoulder so quarter panel and pillar read as one surface
    side = lambda m: np.where(m.A['q'] > .985, sdf(m.V[:, 0], m.V[:, 2], DLO), 9.)
    g = cut(g, side(g) + .015)
    g = cut(g, side(g))
    f = side(g)
    fm = face_mean(g, f)
    glass = g.sub(fm < -.015)
    trim = g.sub((fm >= -.015) & (fm < 0))
    g = g.sub(fm >= 0)
    # B pillar and quarter window bars
    bp = np.array([pz(527, 98), pz(510, 172), pz(518, 172), pz(535.5, 98)])
    qb = bp
    pil = lambda m: np.minimum(sdf(m.V[:, 0], m.V[:, 2], bp), sdf(m.V[:, 0], m.V[:, 2], qb))
    glass = cut(glass, pil(glass))
    k = face_mean(glass, pil(glass)) < 0
    add('pillar_b', glass.sub(k), 'gloss_black')
    gs = glass.sub(~k)
    add('glass_side', thick(gs, .0040), 'glass')
    add('seal_side', join([seal(gs, .0040, .0030, .0010), seal(join_keep(trim), .0026, .0022, .0036)]), 'rubber')
    o = trim.A['n'] * .0035
    trim.V = trim.V + o
    add('trim', trim, 'gloss_black')

    def ws(m):
        yn = m.A['q'] * 1.0
        x = m.A['xs']
        top = .165 - .03 * yn**2
        return np.maximum.reduce([(yn - .935) * .6, top - x, x - .748])

    def rw(m):
        yn = m.A['q']
        x = m.A['xs']
        return np.maximum.reduce([(yn - .87) * .6, x + 1.235 + .02 * yn**2, -1.885 - x])

    for nm, fn in (('glass_front', ws), ('glass_rear', rw)):
        g = cut(g, fn(g))
        g = cut(g, fn(g) + .022)
        fm = face_mean(g, fn(g))
        add(nm, thick(g.sub(fm < -.022), .0048), 'glass'); add('seal_' + nm[6:], seal(g.sub(fm < 0), .0042, .0030, .0008, lambda p: np.abs(p[:, 1]) < 1e-3), 'rubber')
        add(nm + '_frit', g.sub((fm >= -.022) & (fm < 0)), 'gloss_black')
        g = g.sub(fm >= 0)
    # black cowl where the shell meets the hood
    f = lambda m: np.maximum(.748 - m.A['xs'], m.A['q'] - .97)
    g = cut(g, f(g))
    k = face_mean(g, f(g)) < 0
    add('cowl', g.sub(k), 'plastic')
    g = g.sub(~k)
    add('roof', g, 'paint')

    # --- lamps, grille, intakes
    hl = reg['headlight']
    add('hl_cover', hl, 'clear')
    add('hl_inner', M(hl.V - hl.A['n'] * .003, hl.F[:, ::-1], {'n': -hl.A['n']}), 'clear')
    add('hl_back', recess(hl, .085), 'lamp_house')
    P, N = surf(*resample(np.vstack([HEADL, HEADL[:1]]), .006)[:-1].T, -.0006)
    add('hl_seal', tube(P, N, .0026, .0022, closed=True, n=10), 'rubber')
    tl = reg['tail']
    add('tl_cover', tl, 'tail_cover')
    add('tl_back', recess(tl, .032), 'tail_house')
    kd = reg['kidney']
    add('kid_back', recess(kd, .05), 'black')
    kpath = resample(np.vstack([KIDNEY, KIDNEY[:1]]), .008)[:-1]
    P, N = surf(kpath[:, 0], kpath[:, 1], .002)
    add('kid_ring', tube(P, N, .0100, .0100, closed=True, n=20, power=3.0), 'gloss_black')
    slats = []
    for y in np.arange(.042, .43, .0235):
        z = np.linspace(.49, .675, 40)
        a = np.full(40, float(a_front(y)))
        ok = sdf(a, z, KIDNEY) < .004
        if ok.sum() > 4:
            p, n = surf(a[ok], z[ok], -.012)
            slats.append(tube(p, n, .0045, .013, n=14, power=3.4))
    add('kid_slats', join(slats), 'gloss_black')
    for nm in ('intake_c', 'intake_s'):
        add(nm, recess(reg[nm], .06), 'black')
    bars = []
    for z in (.238, .270, .302, .334, .366):
        for poly, off, y0, y1 in ((CUT_C, CIN, 0, .44), (CUT_S, SIN, .46, .90)):
            a = np.linspace(float(a_front(y0)), float(a_front(y1)), 90)
            ok = sdf(a, np.full(90, z), poly) + off < .004
            if ok.sum() > 4:
                p, n = surf(a[ok], np.full(ok.sum(), z), -.016)
                bars.append(tube(p, n, .0040, .010, n=12, power=3))
    for a in np.arange(.06, 1.02, .055):       # vertical webs of the lower mesh
        z = np.linspace(.21, .41, 30); aa = np.full(30, a)
        for poly, off in ((CUT_C, CIN), (CUT_S, SIN)):
            ok = sdf(aa, z, poly) + off < .004
            if ok.sum() > 4:
                p, n = surf(aa[ok], z[ok], -.022)
                bars.append(tube(p, n, .0025, .008, n=8, power=3))
    add('intake_bars', join(bars), 'plastic')
    lamp = headlamp(hl)
    for k, (m, mat) in lamp.items():
        add('hl_' + k, m, mat)

    # tail lamp: stacked L light bars
    b = []
    for k, (zb_, y0, xt, zt) in enumerate(((.782, .405, -2.052, .858), (.813, .382, -2.090, .874), (.843, .362, -2.135, .888))):
        s = fz([(y0, zb_ + .004), (.46, zb_), (.538, zb_)], True)
        p, n = surf(*resample(s, .01).T, -.010)
        b.append(tube(p, n, .0052, .004, n=10, taper=True))
        o = .030 * k
        s = fz([(.592, zb_), (.66, zb_ + .002), (.735 - o * .4, zb_ + .010), ('x', -2.215 - o * .4, zb_ + .024 + o * .1), ('x', (xt - 2.215) / 2 - o * .2, (zb_ + zt) / 2 + .014), ('x', xt, zt)], True)
        p, n = surf(*resample(smooth_poly(s, closed=False), .008).T, -.010)
        b.append(tube(p, n, .0056, .004, n=10, taper=True))
    add('tl_bars', join(b), 'led_red')
    add('reflector', reg['refl'], 'red_refl')

    # side gill with chrome blade
    add('gill', recess(reg['gill'], .010), 'gloss_black')
    # door handles
    for i, (xc, zc) in enumerate(HANDLES):
        c = reg[f'cup{i}']
        dist = -sdf(c.A['a'], c.V[:, 2], handle_poly(xc, zc))
        dep = .024 * sstep(0, .034, dist)
        cc = M(c.V - c.A['n'] * dep[:, None], c.F, {'n': c.A['n']})
        fn = np.cross(cc.V[cc.F[:, 1]] - cc.V[cc.F[:, 0]], cc.V[cc.F[:, 2]] - cc.V[cc.F[:, 0]])
        N = np.zeros_like(cc.V)
        for j in range(3):
            np.add.at(N, cc.F[:, j], fn)
        cc.A['n'] = unit(N)
        add(f'cup{i}', cc, 'paint')
        u = np.linspace(-1, 1, 60)
        off = .020 * (1 - np.abs(u)**6) + .004
        p, n = surf(a_of_x(xc) + u * .102, zc + .003 + .004 * u - .003 * u**2, off - .004)
        add(f'handle{i}', tube(p, n, .0165, .0085, n=20, taper=True, power=2.6), 'paint')
        p, n = surf(a_of_x(xc) + u * .094, zc + .003 + .004 * u - .003 * u**2, off + .0035)
        add(f'handle_c{i}', tube(p, n, .0035, .0022, n=10, taper=True), 'chrome')

    # mirrors
    mc = np.array([.428, .918, .998])
    mm = superellipsoid(mc, [.092, .108, .066], .72, .78, 60, 90)
    # sweep the shell: narrower and lower towards the door
    t = (mc[1] + .108 - mm.V[:, 1]) / .216
    mm.V[:, 2] = mc[2] + (mm.V[:, 2] - mc[2]) * (1 - .22 * t) - .012 * t
    mm.V[:, 0] -= .030 * (1 - t)**1.5
    f = lambda m: m.V[:, 0] - (.384 - .03 * (m.V[:, 1] - .918))
    mm = cut(mm, f(mm))
    front = mm.sub(face_mean(mm, f(mm)) > 0)
    low = lambda m: m.V[:, 2] - (.966 + .10 * (m.V[:, 0] - .384))
    front = cut(front, low(front))
    k = face_mean(front, low(front)) > 0
    add('mirror', front.sub(k), 'paint')
    add('mirror_low', front.sub(~k), 'gloss_black')
    E = boundary(join([front]))
    fb = join([front])
    pts = fb.V[np.unique(E)]
    pts = pts[np.abs(pts[:, 0] - (.384 - .03 * (pts[:, 1] - .918))) < .004]
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 2] - c[2], pts[:, 1] - c[1]))]
    n = len(pts)
    F = np.stack([np.arange(n), np.roll(np.arange(n), -1), np.full(n, n)], 1)
    Vm = np.vstack([pts + [.006, 0, 0], c + [.006, 0, 0]])
    gl = M(Vm, F, {'n': np.tile([-1., 0, 0], (n + 1, 1))})
    add('mirror_glass', gl, 'mirror_glass')
    add('mirror_arm', tube(smooth_poly([(.520, .770, .916), (.500, .82, .934), (.455, .905, .962)], closed=False), [0, 0, 1], .046, .021, n=16, power=3), 'gloss_black')
    s = np.linspace(0, 1, 30)
    p = np.stack([.512 - .055 * s**2.2, .895 + .125 * s, .988 + .004 * s], 1)
    add('mirror_led', tube(p, [0, 0, 1], .003, .004, n=8, taper=True), 'plastic')

    # shark fin, exhausts, black belt strip
    fin = []
    for z in np.linspace(0, 1, 14):
        w = .034 * (1 - z)**.8 + .002
        l0, l1 = -1.185 + .13 * z**.8 * .95, 0
        L = .085 * (1 - z * .72)
        th = np.linspace(0, 2 * np.pi, 33)
        cx = -1.065 - .070 * z
        fin.append(np.stack([cx + L * np.cos(th), w * np.sin(th) * (1 - .35 * np.cos(th)), np.full(33, 1.312 + .074 * z)], 1))
    fg = grid(np.array(fin))
    if (fg.A['n'] * (fg.V - [-1.07, 0, 1.33])).sum() < 0:
        fg.F, fg.A['n'] = fg.F[:, ::-1], -fg.A['n']
    add('fin', fg, 'paint', False)
    ex = revolve([(.030, .0), (.041, .0), (.044, -.006), (.044, -.16)], 48)
    ex.V = np.stack([-2.455 - ex.V[:, 1], ex.V[:, 0] + .52, ex.V[:, 2] + .290], 1)
    ex.V[:, 0] += .075
    ex.V[:, 2] += .012
    ex.A['n'] = np.stack([-ex.A['n'][:, 1], ex.A['n'][:, 0], ex.A['n'][:, 2]], 1)
    add('exhaust', ex, 'chrome')
    xs = np.linspace(.70, -1.31, 160)
    e = np.stack([xs, _ty(xs), _tz(xs)], 1)
    add('belt', tube(e + [0, .001, .003], [0, 0, 1], .006, .006, n=10, taper=True), 'gloss_black')

    # emblems: (position, normal, up, radius) for the scene to texture
    hp = hood()
    i = np.argmin(np.hypot(hp.V[:, 0] - 2.0, hp.V[:, 1]))
    p, n = surf(0., .694)
    parts['_emblems'] = [(p, unit(n), .038)]
    p, n = surf(ALEN, .930)
    parts['_emblems'].append((p, unit(n), .041))
    p, n = surf(a_rear(.44), .905)
    parts['_badge'] = (p * [1, -1, 1], unit(n) * [1, -1, 1])
    p, n = surf(ALEN, .765)
    q, k = surf(0., .428)
    parts['_plates'] = [(p + n * .004, n), (q + k * .012, k)]

    # floor pan and wheel wells
    fl = [box([0, 0, .205], [1.02, .78, .020]), box([1.62, 0, .215], [.30, .50, .018]), box([-1.95, 0, .290], [.30, .56, .025])]
    fl += [box([0, y, .183], [.95, .020, .010]) for y in (-.62, -.42, -.22, .22, .42, .62)] + [superellipsoid([-2.02, 0, .325], [.18, .48, .070], .5, .4, 20, 30)]
    for xc, yy in ((XF, .62), (XR, .60)):
        for s_ in (-1, 1):
            fl += [tube(np.array([[xc - .18, s_ * .30, .25], [xc - .06, s_ * .50, .24], [xc, s_ * yy, .225]]), [0, 0, 1], .030, .016, n=12, power=3), tube(np.array([[xc + .12, s_ * .30, .26], [xc + .07, s_ * .48, .25], [xc, s_ * yy, .235]]), [0, 0, 1], .020, .016, n=12),
                   tube(np.array([[xc - .02, s_ * .56, .30], [xc - .03, s_ * .54, .50], [xc - .04, s_ * .52, .70]]), [1, 0, 0], .050, .050, n=20)]
    add('floor', join(fl), 'under', False)
    for xc, nm in ((XF, 'f'), (XR, 'r')):
        w = revolve([(.378, .80 + .11), (.378, .50), (.05, .50)], 72)
        w.V = w.V[:, [0, 1, 2]] + [xc, 0, RT + .01]
        c = w.V[w.F].mean(1)
        w = w.sub(c[:, 2] > .285)
        w.V[:, 1] = np.minimum(w.V[:, 1], .868)
        add('well_' + nm, w, 'liner')

    # sensors, washers, tow eye cover: hairline details on the bumpers
    ln = []
    for y, z, r_, rear in ((.255, .448, .0095, False), (.672, .492, .0095, False), (.30, .520, .0095, True), (.690, .540, .0095, True)):
        t = np.linspace(0, 2 * np.pi, 40, endpoint=False); a0 = float((a_rear if rear else a_front)(y))
        p, n = surf(a0 + r_ * np.cos(t), z + r_ * np.sin(t), .0002); ln.append(tube(p, n, .0009, .0007, closed=True, n=6))
    for rect in (round_poly(fz([(.600, .505), (.715, .513), (.712, .535), (.600, .527)]), .006),):
        p, n = surf(*resample(np.vstack([rect, rect[:1]]), .004)[:-1].T, .0); ln.append(tube(p, n, .0011, .0008, closed=True, n=6))
    add('hairlines', join(ln), 'rubber')

    # cabin: dash with binnacle, screens, wheel, seats, headliner, a driver
    dash = superellipsoid([.50, 0, .845], [.30, .70, .085], .45, .30, 40, 60)
    add('dash', join([dash, superellipsoid([.36, .36, .925], [.13, .17, .035], .7, .6, 24, 36), superellipsoid([.10, 0, .60], [.42, .11, .13], .4, .4, 24, 30)]), 'leather', False)
    add('screen', box([.318, 0, .955], [.004, .115, .036]), 'idrive', False)
    add('cluster', box([.262, .36, .915], [.003, .110, .026]), 'cluster', False)
    wc = np.array([.10, .36, .860]); ax = unit(np.array([-.91, 0, .42])); t = np.linspace(0, 2 * np.pi, 90, endpoint=False); e1, e2 = np.array([0, 1., 0]), np.cross(ax, [0, 1., 0])
    st = [tube(wc + .183 * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)), ax, .0155, .0155, closed=True, n=16), superellipsoid(wc - ax * .02, [.045, .070, .060], .8, .8, 20, 28)]
    for a in (0, np.pi, 1.5 * np.pi):
        d = np.cos(a) * e1 + np.sin(a) * e2; st.append(tube(np.stack([wc + d * r_ - ax * .012 for r_ in np.linspace(.05, .18, 8)]), ax, .022, .008, n=12, power=3))
    add('steer', join(st), 'leather', False)
    seats = []
    for x, y in ((-.36, .36), (-1.12, .34)):
        for z, w, dp in ((.62, .24, .085), (.76, .235, .080), (.90, .215, .070), (1.00, .19, .060)):
            seats.append(superellipsoid([x - (z - .6) * .30, y, z], [dp, w, .095], .6, .5, 24, 32))
        seats += [superellipsoid([x + .02 - .16, y, 1.125 if x > -.6 else 1.075], [.050, .130, .072], .6, .6, 20, 28), superellipsoid([x + .27, y, .50], [.27, .25, .10], .5, .5, 20, 28)]
    add('seats', join(seats), 'leather')
    hd = np.array([-.265, .355, 1.165])
    man = [superellipsoid(hd, [.098, .078, .118], 1., 1., 40, 50), superellipsoid(hd - [.012, 0, .13], [.058, .056, .075], 1., 1., 20, 28)]
    add('driver_head', join(man), 'skin', False)
    hair = superellipsoid(hd + [-.016, 0, .022], [.102, .084, .112], .95, .95, 40, 50); hair = hair.sub(~((hair.V[hair.F].mean(1)[:, 0] > hd[0] + .030) & (hair.V[hair.F].mean(1)[:, 2] < hd[2] + .075)) & (hair.V[hair.F].mean(1)[:, 2] > hd[2] - .045))
    add('driver_hair', hair, 'black', False)
    body = [superellipsoid([-.31, .355, .83], [.125, .205, .245], .75, .75, 36, 46)]
    for s_, a in ((1, .95), (-1, 2.2)):
        hnd = wc + .183 * (np.cos(a if s_ > 0 else np.pi - .95) * e1 + np.sin(a if s_ > 0 else np.pi - .95) * e2)
        arm = smooth_poly([[-.31, .355 + s_ * .205, .985], [-.17, .355 + s_ * .250, .82], hnd + [-.03, s_ * .02, -.02]], closed=False, n=16)
        body.append(tube(arm, [0, 0, 1], .046, .048, n=16, taper=True))
    add('driver', join(body), 'cloth', False)
    add('parcel', box([-1.60, 0, .955], [.28, .58, .02]), 'black', False)
    sh = g.sub((np.abs(g.V[g.F].mean(1)[:, 1]) < .56))
    add('headliner', M(sh.V - sh.A['n'] * .030, sh.F[:, ::-1], {'n': -sh.A['n']}), 'cloth')
    add('door_card', box([-.10, .775, .70], [.72, .012, .20]), 'leather')
    return parts


# ------------------------------------------------------------------ wheel, centred on the origin, outer face at +y
def wheel():
    P = {}
    # tyre 245/40 R19: profile (radius, y)
    w = .1235
    prof = []
    side = smooth_poly([(.243, .100), (.257, .1085), (.272, .1165), (.292, .1180), (.310, .1140), (.3210, .1050), (.3270, .0940)], closed=False, n=10)
    tread = [(.3270 + .0040 * (1 - (y / .094)**2), y) for y in np.linspace(.094, -.094, 60)][1:-1]
    prof = np.vstack([side, tread, side[::-1] * [1, -1]])
    # rim protector rib and lettering ridge
    r, y = prof[:, 0], prof[:, 1]
    y = y + np.sign(y) * (.0022 * np.exp(-((r - .262) / .0030)**2) + .0009 * np.exp(-((r - .303) / .0012)**2) + .0009 * np.exp(-((r - .279) / .0012)**2))
    # circumferential grooves
    g = np.zeros_like(r)
    for yc in (-.056, -.019, .019, .056):
        g += .0062 * (np.abs(prof[:, 1] - yc) < .0052) * (r > .3255)
    P['tyre'] = (revolve(np.stack([r - g, y], 1), 220), 'tyre')
    # barrel and flange
    rim = smooth_poly([(.2445, .100), (.2545, .1075), (.2540, .1150), (.2480, .1165), (.2420, .1115), (.2365, .098), (.2320, .075), (.2260, .03), (.2200, -.03), (.2260, -.10)], closed=False, n=8)
    P['barrel'] = (revolve(rim, 160), 'rim')
    # ten blades in five V pairs
    blades = []
    nr, ns = 40, 25
    for k in range(5):
        for sg in (-1, 1):
            r = np.linspace(.052, .2405, nr)
            u = (r - r[0]) / (r[-1] - r[0])
            ang = np.deg2rad(k * 72 + 90) + sg * np.deg2rad(6.5 + 7.0 * u**1.1)
            half = .0190 - .0050 * np.sin(np.pi * np.clip(u * 1.0, 0, 1)) + .003 * u**6
            face = .078 + .030 * u**1.5 - .010 * np.sin(np.pi * u)      # concave face
            depth = .036 - .014 * u
            th = np.linspace(0, 2 * np.pi, ns)
            c, s = np.cos(th), np.sin(th)
            pw = .42
            cu, su = np.sign(c) * np.abs(c)**pw, np.sign(s) * np.abs(s)**pw
            lat = half[:, None] * cu[None] * (1 - .16 * su[None])
            ax = face[:, None] - depth[:, None] * .5 * (1 - su[None])
            er, et = np.stack([np.cos(ang), 0 * ang, np.sin(ang)], 1), np.stack([-np.sin(ang), 0 * ang, np.cos(ang)], 1)
            G = er[:, None] * r[:, None, None] + et[:, None] * lat[..., None] + ax[..., None] * np.array([0, 1, 0])
            m = grid(G)
            mid = G.mean(1, keepdims=True).repeat(ns, 1).reshape(-1, 3)
            if (m.A['n'] * (m.V - mid)).sum() < 0:
                m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
            blades.append(m)
    P['blades'] = (join(blades), 'rim')
    hub = revolve(smooth_poly([(.0, .0835), (.030, .0835), (.0345, .0815), (.0365, .076), (.060, .071), (.072, .062), (.076, .02)], closed=False, n=8), 80)
    P['hub'] = (hub, 'rim')
    cap = np.linspace(0, .0335, 12)
    P['cap'] = (revolve(np.stack([cap, .0845 + .0015 * (1 - (cap / .0335)**2)], 1), 64), 'roundel')
    bolts = []
    for k in range(5):
        a = np.deg2rad(k * 72 + 90 + 36)
        b = revolve([(.0, .066), (.0075, .066), (.0088, .064), (.0092, .045)], 24)
        b.V = b.V + [.056 * np.cos(a), 0, .056 * np.sin(a)]
        bolts.append(b)
    P['bolts'] = (join(bolts), 'steel')
    for k, (m, mat) in P.items():
        if (m.A['n'][:, 1] * np.sign(m.V[:, 1] + 1e-9)).sum() < 0 and k in ('tyre', 'hub', 'cap', 'bolts'):
            m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
    return P


def brake():
    """Static disc and caliper, wheel-centred."""
    d = revolve([(.085, .030), (.172, .030), (.174, .028), (.174, .002), (.172, .0)], 120)
    h = revolve([(.0, .048), (.078, .048), (.085, .044), (.085, .02)], 60)
    out = {'disc': (d, 'disc'), 'hat': (h, 'steel')}
    th = np.linspace(np.deg2rad(150), np.deg2rad(212), 30)
    p = np.stack([.142 * np.cos(th), np.full(30, .018), .142 * np.sin(th)], 1)
    out['caliper'] = (tube(p, [0, 1, 0], .038, .040, n=20, taper=True, power=4), 'caliper')
    for k, (m, mat) in out.items():
        if k != 'caliper' and m.A['n'][:, 1].sum() < 0:
            m.F, m.A['n'] = m.F[:, ::-1], -m.A['n']
    return out


def cached():
    """build(), stored on disk until this file or geo.py changes."""
    import hashlib, os, pickle
    h = os.path.dirname(os.path.abspath(__file__)); k = hashlib.md5(open(f'{h}/car.py', 'rb').read() + open(f'{h}/geo.py', 'rb').read()).hexdigest()[:12]
    f = f'{h}/tex/car_{k}.pkl'
    if not os.path.exists(f):
        for o in os.listdir(f'{h}/tex'):
            if o.startswith('car_') and o.endswith('.pkl'):
                os.remove(f'{h}/tex/{o}')
        p = build(); pickle.dump(p, open(f + '.tmp', 'wb'), 4); os.replace(f + '.tmp', f)
        return p
    return pickle.load(open(f, 'rb'))


if __name__ == '__main__':
    import time
    t = time.time()
    p = build()
    for k, v in p.items():
        if k[0] == '_':
            continue
        m, mat = v
        print(f'{k:16s}{mat:14s}{len(m.F):8d}', np.round(m.V.min(0), 2), np.round(m.V.max(0), 2))
    print(round(time.time() - t, 1), 's')

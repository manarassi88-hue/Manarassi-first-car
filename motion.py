"""The 15 s edit: seven shots at 24 fps through an ALEXA 35 size gate, camera carried by a tracking car. Plain functions of time."""
import numpy as np

FPS, DUR = 24, 15.0
NF = int(FPS * DUR)
RT = 0.331
V = np.deg2rad(78) * RT * FPS       # 10.8 m/s = 39 km/h. 78 degrees of wheel per frame, spokes repeat every 72
SHUTTER = 0.5                       # 180 degrees, 1/48 s
GATE_H, GATE_W = 27.99, 27.99 * 9 / 16      # open gate long side, mm, camera turned for 9:16
CAR0 = 0.0


def car_x(t):
    return CAR0 + V * t


def car_pose(t):
    """x, heave, pitch, roll on a wet, slightly uneven street."""
    h = .0032 * np.sin(2 * np.pi * .71 * t) + .0017 * np.sin(2 * np.pi * 1.37 * t + 1.1) + .0008 * np.sin(2 * np.pi * 3.1 * t + .4)
    p = .0016 * np.sin(2 * np.pi * .63 * t + .6) + .0005 * np.sin(2 * np.pi * 2.3 * t)
    r = .0022 * np.sin(2 * np.pi * .47 * t + 2.0) + .0006 * np.sin(2 * np.pi * 1.9 * t + .7)
    return car_x(t), h, p, r


# name, first frame, last frame + 1, focal length, f-stop, camera path, look-at path, focus path (metres from the car's centre on the ground)
SHOTS = [
    dict(n='lines', f=(0, 66), lens=24, stop=2.8, cam=[(24.5, -2.02, .20), (18.5, -1.98, .22), (12.6, -1.86, .30)], tgt=[(16.0, -1.35, .42), (9.5, -1.05, .52), (3.2, -.70, .72)], foc=[(21.0, -1.8, .02), (9.5, -1.3, .2), (2.2, -.5, .6)], vib=1.0, ev=.25, drops=3),
    dict(n='front', f=(66, 126), lens=35, stop=4.0, cam=[(8.45, -3.05, .80), (7.70, -2.98, .72), (7.05, -2.95, .64)], tgt=[(1.05, -.02, 1.02), (1.02, -.02, .98), (1.00, -.04, .92)], foc=[(2.0, -.6, .6), (1.95, -.65, .6), (1.9, -.7, .6)], vib=1.0, ev=.3, drops=4, mix=dict(spray=.6, mist=1.4, rain=.75)),
    dict(n='lamp', f=(126, 156), lens=100, stop=5.6, cam=[(3.62, -1.78, .74), (3.50, -1.94, .71), (3.36, -2.10, .68)], tgt=[(2.00, -.655, .585), (1.985, -.680, .587), (1.97, -.705, .589)], foc=[(2.02, -.64, .60), (2.01, -.655, .60), (2.00, -.67, .60)], vib=.35, ev=-.65, drops=0),
    dict(n='wheel', f=(156, 204), lens=85, stop=4.0, cam=[(3.95, -5.75, .27), (3.40, -5.90, .25), (2.80, -6.00, .24)], tgt=[(1.37, -.88, .375), (1.33, -.88, .365), (1.29, -.88, .355)], foc=[(1.41, -.89, .30)] * 3, vib=.6, ev=.3, drops=0),
    dict(n='flank', f=(204, 246), lens=50, stop=4.0, cam=[(1.95, -3.05, .92), (.50, -3.00, .98), (-.95, -3.05, .90)], tgt=[(.75, -.86, .74), (-.70, -.84, .80), (-2.05, -.80, .72)], foc=[(.80, -.90, .8), (-.60, -.90, .8), (-1.80, -.90, .8)], vib=.8, ev=.1, drops=0),
    dict(n='side', f=(246, 294), lens=35, stop=1.4, cam=[(-.90, -12.60, .62), (-.15, -12.60, .62), (.60, -12.60, .62)], tgt=[(-.45, -.5, 2.45), (-.05, -.5, 2.45), (.35, -.5, 2.45)], foc=[(0., -.9, .7)] * 3, vib=.6, ev=.35, drops=2, mix=dict(spray=.7, mist=1.2)),
    dict(n='rear', f=(294, 360), lens=35, stop=3.2, cam=[(-8.1, 1.95, 1.02), (-9.1, 1.60, 1.24), (-10.3, 1.20, 1.60)], tgt=[(4.0, -1.25, 1.90), (6.0, -1.65, 2.60), (8.0, -2.05, 3.30)], foc=[(-2.3, .2, .8), (-2.2, .2, .8), (6.0, 0, 1.)], vib=1.0, ev=.15, drops=4, wb=(.88, 1.0, 1.13), mix=dict(spray=.22, mist=2.2, rain=.55)),
]


def shot_of(f):
    for s in SHOTS:
        if s['f'][0] <= f < s['f'][1]:
            return s
    return SHOTS[-1] if f >= NF else SHOTS[0]


def _path(P, u):
    """Quadratic through three points with softened ends, defined slightly outside 0..1 for motion blur."""
    P = np.asarray(P, float); u = u + .035 * np.sin(2 * np.pi * u)
    return P[0] * (1 - u) * (1 - 2 * u) + P[1] * 4 * u * (1 - u) + P[2] * u * (2 * u - 1)


def _shake(t, seed, k):
    """Rig vibration: slow operator drift plus damped road buzz."""
    r = np.random.default_rng(seed); o = 0.
    for f, a in ((.31, 1.), (.67, .55), (1.3, .30), (2.9, .16), (5.3, .10), (8.7, .055)):
        o += a * np.sin(2 * np.pi * f * (1 + .1 * r.random()) * t + 6.283 * r.random())
    return o * k


def camera(t, shot=None):
    """World position, look-at, roll, focal length (mm, with breathing), focus distance, f-stop."""
    s = shot or shot_of(int(np.floor(t * FPS + 1e-6)))
    a, b = s['f']; u = (t * FPS - a) / (b - 1 - a); i = SHOTS.index(s); k = s['vib']
    d = lambda j, m: _shake(t, 100 * i + j, m * k)
    x = car_x(t)
    pos = _path(s['cam'], u) + [x + d(0, .006), d(1, .005), d(2, .0045)]
    tgt = _path(s['tgt'], u) + [x, 0, 0]
    L = np.linalg.norm(tgt - pos)
    tgt = tgt + np.array([0, d(3, .0011), d(4, .0010)]) * L
    foc = _path(s['foc'], u) + [x, 0, 0]
    ax = (tgt - pos) / L
    fd = float((foc - pos) @ ax) * (1 + _shake(t, 100 * i + 9, .0012))
    lens = s['lens'] * (1 + .9 * s['lens'] / 1000 / fd)          # breathing: the field tightens as focus comes closer
    return pos, tgt, _shake(t, 100 * i + 7, .0011 * k), lens, fd, s['stop']


# street layout, shared by the renderer and the atmosphere / rain pass
LANE = 3.6
LAMP_DX, LAMP_Y, LAMP_H, LAMP_ARM = 27.0, 7.6, 10.4, 2.5
PROM_DX, PROM_Y, PROM_H = 13.5, -12.8, 4.4
X_MIN, X_MAX = -108.0, 432.0
LAMPS = np.arange(X_MIN, X_MAX, LAMP_DX) + 6.0
PROMS = np.arange(X_MIN, X_MAX, PROM_DX) + 2.0
WARM, COOL = (1.0, .70, .41), (.86, .93, 1.0)       # high pressure sodium, white LED
TOWERS = (car_x(15) + 560, -84.0)
SIGN_X = car_x(15) + 41.0

# the five mandatory stills
TESTS = {'front': 100, 'lamp': 141, 'wheel': 182, 'side': 254, 'rear': 340}

if __name__ == '__main__':
    print('speed %.1f km/h, wheel per frame %.0f deg, blur per frame %.0f deg' % (V * 3.6, np.rad2deg(V / FPS / RT), np.rad2deg(V / FPS / RT * SHUTTER)))
    for s in SHOTS:
        t = np.arange(*s['f']) / FPS
        C = [camera(a, s) for a in t]
        rel = np.array([c[0] - [car_x(a), 0, 0] for c, a in zip(C, t)]); v = np.gradient(rel, t, axis=0); w = np.gradient(v, t, axis=0)
        print('%-6s %4.2f s  %3d mm  focus %.2f-%.2f m  speed over car <= %.2f m/s, accel <= %.1f m/s2' % (s['n'], len(t) / FPS, s['lens'], min(c[4] for c in C), max(c[4] for c in C), np.linalg.norm(v, axis=1).max(), np.linalg.norm(w, axis=1).max()))

"""Bakes surface detail once so the renderer only does texture look-ups:
   ripples/  physically dispersive ripples from random raindrops on a periodic patch, one normal map per frame
   asphalt   aggregate normals (RG), height (B)
   beads     raindrop relief for the car body"""
import numpy as np, os, cv2
from numba import njit, prange
import motion as mo
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tex'); os.makedirs(D + '/ripples', exist_ok=True)
RIP_TILE, ASP_TILE, BEAD_TILE = 2.4, 3.0, .32


def ripples(n=512, L=RIP_TILE, rate=58., seed=4):
    rng = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(n, L / n) * 2 * np.pi
    kx, ky = np.meshgrid(k1, k1, indexing='xy'); k = np.hypot(kx, ky)
    w = np.sqrt(9.81 * k + 7.3e-5 * k**3)                       # gravity-capillary dispersion
    damp = 5.5 + 2.2e-5 * k**2
    src = np.exp(-(k * .0052)**2 / 2) * (k * .0052)**1.0        # crater-like impulse
    src[k > k1.max() * .92] = 0
    A = np.zeros((n, n), complex); warm = 24; dt = 1 / mo.FPS
    for f in range(-warm, mo.NF + 1):
        A *= np.exp((1j * w - damp) * dt)
        for _ in range(rng.poisson(rate * L * L * dt)):
            x, y, tau, a = rng.uniform(0, L), rng.uniform(0, L), rng.uniform(0, dt), rng.lognormal(0, .45)
            A += a * src * np.exp(-1j * (kx * x + ky * y) + (1j * w - damp) * tau)
        if f >= 0:
            gx = np.fft.ifft2(1j * kx * A).real; gy = np.fft.ifft2(1j * ky * A).real
            if f == 0:
                s = 4.2 * np.sqrt((gx**2 + gy**2).mean())
            im = np.stack([.5 - .5 * gx / s, .5 - .5 * gy / s, np.full_like(gx, .5)], -1)
            im = (np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)[::-1, :, ::-1]
            cv2.imwrite(f'{D}/ripples/{f:04d}.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 1])


@njit(parallel=True, cache=True)
def stones(n, m, px, py, h, ang, ecc):
    out = np.zeros((n, n), np.float32); cell = n / m
    for i in prange(n):
        for j in range(n):
            ci, cj = int(i / cell), int(j / cell); best = 0.
            for a in range(ci - 2, ci + 3):
                for b in range(cj - 2, cj + 3):
                    q = (a % m) * m + (b % m)
                    dy = i / cell - (a + py[q]); dx = j / cell - (b + px[q])
                    c, s = np.cos(ang[q]), np.sin(ang[q])
                    u, v = (dx * c + dy * s) * ecc[q], (-dx * s + dy * c) / ecc[q]
                    d = (u**4 + v**4)**.25 / .60
                    if d < 1:
                        z = h[q] * (1 - d**3.2)
                        if z > best: best = z
            out[i, j] = best
    return out


def wrap_blur(a, s):
    p = int(s * 4) + 2
    return cv2.GaussianBlur(np.pad(a, p, mode='wrap'), (0, 0), s)[p:-p, p:-p]


def asphalt(n=2048, L=ASP_TILE):
    rng = np.random.default_rng(2); H = np.zeros((n, n), np.float32)
    for m, amp in ((250, 1.), (430, .55)):
        q = m * m
        H = np.maximum(H, amp * stones(n, m, rng.random(q), rng.random(q), rng.uniform(.35, 1, q)**1.4, rng.uniform(0, 3.14, q), rng.uniform(.85, 1.2, q)))
    H += .10 * wrap_blur(rng.random((n, n)).astype(np.float32), 1.)
    H = wrap_blur(H, .8)
    e = L / n
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (2 * e) * .0016; gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / (2 * e) * .0016
    im = np.stack([.5 - gx * .5, .5 - gy * .5, np.clip(H, 0, 1)], -1)
    cv2.imwrite(f'{D}/asphalt.png', (np.clip(im, 0, 1) * 255).astype(np.uint8)[::-1, :, ::-1])


def beads(n=1536, L=BEAD_TILE, seed=8):
    rng = np.random.default_rng(seed); H = np.zeros((n, n), np.float32); occ = np.zeros((n, n), np.uint8)
    e = L / n

    def put(x, y, r, el=1., p=1.):
        R = int(r * max(el, 1) / e) + 2; i0, j0 = int(y / e), int(x / e)
        ii, jj = np.mgrid[i0 - R:i0 + R + 1, j0 - R:j0 + R + 1]
        dx, dy = jj * e - x, ii * e - y
        d2 = (dx / r)**2 + (dy / (r * el))**2 + .22 * dx * dy / r**2 * p
        z = r * .62 * np.sqrt(np.clip(1 - d2, 0, 1))
        return ii % n, jj % n, z
    # a few trickles leave clear tracks
    for _ in range(9):
        x = rng.uniform(0, L); y = rng.uniform(0, L); ln = rng.uniform(.06, .20); r = rng.uniform(.0018, .0030); ph = rng.uniform(0, 6)
        for s in np.arange(0, ln, .0010):
            xx = x + .0022 * np.sin(s * 70 + ph) + .001 * np.sin(s * 190); rr = r * (.42 + .10 * np.sin(s * 260 + ph))
            i, j, z = put(xx, y + s, rr); H[i, j] = np.maximum(H[i, j], z * .55); occ[i, j] |= z > 0
        i, j, z = put(x, y, r * 1.35, 1.5); H[i, j] = np.maximum(H[i, j], z); occ[i, j] |= z > 0
    for r0, cnt in ((.0040, 90), (.0028, 330), (.0018, 1200), (.0011, 3600), (.0007, 6500)):
        for _ in range(cnt):
            r = r0 * rng.uniform(.8, 1.25); i, j, z = put(rng.uniform(0, L), rng.uniform(0, L), r, rng.uniform(1., 1.25), rng.normal(0, 1))
            if (occ[i, j] & (z > 0)).any(): continue
            H[i, j] = np.maximum(H[i, j], z); occ[i, j] |= z > 0
    H = cv2.GaussianBlur(np.pad(H, 8, mode='wrap'), (0, 0), .9)[8:-8, 8:-8]
    print('bead cover', occ.mean().round(2), 'max mm', (H.max() * 1e3).round(2))
    cv2.imwrite(f'{D}/beads.png', (np.clip(H / .003, 0, 1) * 65535).astype(np.uint16)[::-1])


if __name__ == '__main__':
    asphalt(); beads(); ripples(n=1024)

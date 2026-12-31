"""Overlay the model's side silhouette on the F32 factory-dimension drawing and measure the match.  usage: silhouette.py drawing.jpg out.png"""
import sys, cv2, numpy as np, car, geo
im = cv2.imread(sys.argv[1], 0); Z = 6
g = cv2.resize(im[0:200, 292:945], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
ink = (g < 170).astype(np.uint8)
gy = np.argmax(ink[1000:].sum(1)) + 1000                      # ground line
hub = [cv2.minAreaRect(np.argwhere(ink[gy - int(.50 * 850 / 1):gy - 5, x0:x1])[:, ::-1].astype(np.float32)) for x0, x1 in ()]
ink[gy - 5:] = 0
ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9, 9)))
pad = cv2.copyMakeBorder(1 - ink, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=1); f = pad.copy(); cv2.floodFill(f, None, (0, 0), 2)
m = (f != 2).astype(np.uint8)[2:-2, 2:-2]
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((21, 21)))
n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
# wheel hubs of the drawing (measured on the drawing): scale from the printed 2810 mm wheelbase
hx = np.array([648 / 1.6 - 292, 1268 / 1.6 - 292]) * Z; s = 2.810 / (hx[1] - hx[0])
xs = np.where(m.any(0))[0]; ys = np.where(m.any(1))[0]
print('drawing: length', round((xs[-1] - xs[0]) * s, 3), 'height', round((gy - ys[0]) * s, 3), '(printed 4.638, 1.377); scale', round(s * 1000 * Z, 2), 'mm/px')
mm = m[:gy]
H, W = mm.shape; me = np.zeros_like(mm)
P = car.cached(); tris = []
for k, v in P.items():
    if k[0] != '_':
        q = v[0].sub(v[0].V[v[0].F].mean(1)[:, 1] > -1e-3) if len(v[0].F) > 2e5 else v[0]
        tris.append(q.V[q.F][:, :, [0, 2]])
for xc in (car.XF, car.XR):
    t = car.wheel()['tyre'][0]; tris.append(t.V[t.F][:, :, [0, 2]] + [xc, car.RT])
T = np.concatenate(tris); fr, re = T[..., 0].max(), T[..., 0].min()
print('model: length', round(fr - re, 3), 'height', round(T[..., 1].max(), 3))
px = np.stack([hx[0] + (car.XF - T[..., 0]) / s, H - T[..., 1] / s], -1)
for t in np.round(px).astype(np.int32):
    cv2.fillConvexPoly(me, t, 1)
me = cv2.morphologyEx(me, cv2.MORPH_CLOSE, np.ones((15, 15)))
c, _ = cv2.findContours(me, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(me, c, -1, 1, -1)
i, u = (mm & me).sum(), (mm | me).sum()
print('IoU', round(i / u, 4))
top = lambda q: np.where(q.any(0), q.argmax(0), H).astype(float)
d = np.abs(top(mm) - top(me))[xs[0] + int(.12 / s):xs[-1] - int(.06 / s)] * s * 1000
print('roof/hood/trunk line error mm: mean', d.mean().round(1), 'p95', np.percentile(d, 95).round(1), 'max', d.max().round(1))
o = np.full((H, W, 3), 255, np.uint8); o[(mm == 1) & (me == 1)] = (205, 205, 205); o[(mm == 1) & (me == 0)] = (60, 60, 230); o[(mm == 0) & (me == 1)] = (230, 130, 40)
cv2.imwrite(sys.argv[2], cv2.copyMakeBorder(o, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)))

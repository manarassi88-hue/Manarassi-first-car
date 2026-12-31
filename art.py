"""Every texture in the film, drawn in code."""
import numpy as np, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tex'); os.makedirs(D, exist_ok=True)
FD = '/usr/local/share/fonts/manar-arabic/'


def font(name, size, w=700):
    f = ImageFont.truetype(FD + name + '.ttf', size, layout_engine=ImageFont.Layout.RAQM)
    try: f.set_variation_by_axes([w] if name != 'notosansarabic' else [w, 100])
    except Exception: pass
    return f


def roundel():
    S = 1024; im = Image.new('RGB', (S, S), (12, 12, 13)); d = ImageDraw.Draw(im); c = S / 2
    d.ellipse([4, 4, S-4, S-4], fill=(190, 192, 196)); d.ellipse([26, 26, S-26, S-26], fill=(10, 10, 12))
    r = 300
    d.ellipse([c-r-14, c-r-14, c+r+14, c+r+14], fill=(190, 192, 196))
    for a, col in ((180, (24, 104, 190)), (270, (236, 238, 240)), (0, (24, 104, 190)), (90, (236, 238, 240))):
        d.pieslice([c-r, c-r, c+r, c+r], a, a+90, fill=col)
    f = font('rubik', 168, 600)
    for ch, ang in (('B', 42), ('M', 0), ('W', -42)):
        t = Image.new('RGBA', (S, S), (0,)*4); ImageDraw.Draw(t).text((c, 100), ch, font=f, fill=(225, 227, 230, 255), anchor='mm')
        im.paste(t.rotate(ang, center=(c, c), resample=Image.BICUBIC), (0, 0), t.rotate(ang, center=(c, c), resample=Image.BICUBIC))
    im.save(f'{D}/roundel.png')


def plate():
    W, H = 1560, 330; im = Image.new('RGB', (W, H), (235, 236, 234)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([8, 8, W-8, H-8], 26, outline=(15, 15, 16), width=9)
    d.line([330, 12, 330, H-12], fill=(15, 15, 16), width=6)
    d.text((168, 108), 'الكويت', font=font('notosansarabic', 88, 800), fill=(15, 15, 16), anchor='mm')
    d.text((168, 238), 'KUWAIT', font=font('rubik', 66, 700), fill=(15, 15, 16), anchor='mm')
    d.text(((330+W)/2, H/2+4), '00435', font=font('rubik', 262, 600), fill=(15, 15, 16), anchor='mm')
    im.save(f'{D}/plate.png')


def carbon():
    """2x2 twill: R = tow direction, G = height across the tow, B = fibre noise."""
    n, px = 8, 64; S = n * px; y, x = np.mgrid[0:S, 0:S]; i, j = x // px, y // px
    warp = ((i + j) % 4 < 2)
    u = np.where(warp, x % px, y % px) / px * 2 - 1
    v = np.where(warp, y, x)
    h = np.sqrt(np.clip(1 - (u * .94)**2, 0, 1))
    run = np.where(warp, (y / px + i) % 4, (x / px + j + 2) % 4)       # position along the 2-cell float
    h = h * (.72 + .28 * np.sin(np.pi * np.clip(run / 2, 0, 1)))
    rng = np.random.default_rng(1); f1 = rng.random(S); f2 = rng.random(S)
    fib = np.where(warp, f1[x], f2[y])
    Image.fromarray((np.stack([warp * 1., h, fib], -1) * 255).astype(np.uint8)).save(f'{D}/carbon.png')


def sign():
    W, H = 1600, 900; im = Image.new('RGB', (W, H), (8, 62, 140)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([20, 20, W-20, H-20], 60, outline=(240, 242, 245), width=12)
    d.text((W/2, 280), 'شارع الخليج العربي', font=font('notosansarabic', 178, 700), fill=(245, 246, 248), anchor='mm')
    d.text((W/2, 520), 'Arabian Gulf St', font=font('rubik', 138, 500), fill=(245, 246, 248), anchor='mm')
    d.line([120, 640, W-120, 640], fill=(240, 242, 245), width=6)
    d.text((W-150, 750), 'أبراج الكويت', font=font('notosansarabic', 110, 700), fill=(245, 246, 248), anchor='rm')
    d.text((150, 750), 'Kuwait Towers', font=font('rubik', 92, 500), fill=(245, 246, 248), anchor='lm')
    im.save(f'{D}/sign.png')


def tyre():
    """Sidewall relief, polar: u around, v from bead to shoulder."""
    W, H = 8192, 296; im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im)
    big, mid, small = font('rubik', 74, 700), font('rubik', 46, 600), font('rubik', 24, 500)
    y0, y1 = 150, 86
    for k in range(2):
        x = k * W // 2
        d.text((x + 620, y0), 'GULF  ROAD', font=big, fill=255, anchor='mm'); d.text((x + 1500, y0), 'WET SPORT', font=mid, fill=230, anchor='mm')
        d.text((x + 2450, y0), '225/40 R19  93Y', font=mid, fill=255, anchor='mm'); d.text((x + 3350, y0), 'RADIAL  TUBELESS  EXTRA LOAD', font=small, fill=230, anchor='mm')
        d.text((x + 3350, y0 + 34), 'MAX LOAD 650 kg   MAX PRESS 340 kPa   TREAD 5 PLIES', font=small, fill=200, anchor='mm')
        d.text((x + 1500, y0 + 44), 'DOT 0415   OUTSIDE', font=small, fill=200, anchor='mm')
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.1))).astype(float) / 255 * .55
    v = np.arange(H)[:, None] / H; u = np.arange(W)[None] / W
    for c, w, h in ((.08, .010, .6), (.30, .006, .35), (.74, .006, .35), (.965, .014, .5)):
        a = np.maximum(a, h * np.exp(-((v - c) / w)**2))
    a = np.maximum(a, .22 * (np.sin(u * 2 * np.pi * 420) > 0) * (np.abs(v - .86) < .07))
    Image.fromarray((np.clip(a, 0, 1) * 65535).astype(np.uint16)[::-1] if False else (np.clip(a, 0, 1) * 255).astype(np.uint8)).save(f'{D}/tyre.png')


def road_macro():
    """48 m x 11.1 m of history: R tar-sealed cracks, G patched trenches, B rubber and oil in the wheel tracks."""
    import cv2
    px = 80; W, H = 48 * px, int(11.1 * px); rng = np.random.default_rng(21)
    Y = (np.arange(H) + .5) / px - 5.55; R, G = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    def crack(p, ang, L, w, br=.35):
        q = np.array(p, float); pts = [q.copy()]
        for _ in range(int(L / .05)):
            ang += rng.normal(0, .16); ang *= .985; q = q + .05 * np.array([np.cos(ang), np.sin(ang)]); pts.append(q.copy())
            if rng.random() < .012 * br * 10 * .3: crack(q, ang + rng.choice([-1, 1]) * rng.uniform(.5, 1.1), L * .3, w * .6, 0)
        a = (np.array(pts) * px * 16).astype(np.int32)
        for off in (-W * 16, 0, W * 16):
            cv2.polylines(R, [a + [off, 0]], False, 255, max(1, int(w * px)), cv2.LINE_AA, 4)
    for k in range(7): crack((rng.uniform(0, 48), rng.uniform(.4, 10.7)), rng.choice([0, np.pi]) + rng.normal(0, .15), rng.uniform(2.5, 9), rng.uniform(.012, .03))
    for k in range(5): crack((rng.uniform(0, 48), rng.uniform(0, 2)), np.pi / 2 + rng.normal(0, .1), rng.uniform(3, 8), rng.uniform(.010, .022))
    y = int(5.62 * px); cv2.line(R, (0, y), (W, y + 3), 170, 2, cv2.LINE_AA)                 # paving joint
    for x0, y0, w, h in ((6.0, 6.35, 3.4, 1.1), (21.5, 1.2, 1.3, 9.2), (34.2, 3.0, 5.2, .75), (41.0, 8.0, 2.0, 1.5)):       # utility cuts, sealed edges
        a = (np.array([[x0, y0], [x0 + w, y0 + .04], [x0 + w - .05, y0 + h], [x0 + .03, y0 + h - .03]]) * px).astype(np.int32)
        cv2.fillPoly(G, [a], 255, cv2.LINE_AA); cv2.polylines(R, [a], True, 235, 3, cv2.LINE_AA)
    t = np.zeros(H)
    for lc in (-3.45, 0., 3.45):
        for o in (-.76, .76): t += .55 * np.exp(-((Y - lc - o) / .24)**2)
        t += .32 * np.exp(-((Y - lc) / .20)**2)              # oil drip line
    nz = cv2.resize(rng.random((24, 60)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    B = t[:, None] * (.45 + .75 * nz)
    for k in range(4):                                       # two braking marks
        x0 = rng.uniform(0, 40); yy = rng.choice([-3.45, 0, 3.45]) + rng.normal(0, .12); L = rng.uniform(5, 11); xs = np.arange(W) / px
        f = np.clip((xs - x0) / 1.5, 0, 1) * np.clip((x0 + L - xs) / .8, 0, 1)
        for o in (-.76, .76): B += .6 * f[None] * np.exp(-(((Y - yy - o)[:, None] - .02 * (xs - x0)[None]) / .085)**4)
    im = np.stack([R, G, np.clip(B, 0, 1) * 255], -1).astype(np.uint8)
    Image.fromarray(im[::-1]).save(f'{D}/road_macro.png')


def windows(seed, name, nx, ny, lit, warm):
    """Facade at 24 px per bay: slabs, mullions, rooms with curtains, blinds and uneven lamps."""
    rng = np.random.default_rng(seed); px, py = 24, 30
    im = np.zeros((ny * py, nx * px, 3)); yy, xx = np.mgrid[0:py, 0:px] / np.array([py, px])[:, None, None]
    glass = (xx > .12) & (xx < .90) & (yy > .22) & (yy < .86)
    for j in range(ny):
        fl = rng.random() < .85
        for i in range(nx):
            if j == 0 or not (fl and rng.random() < lit): continue
            c = np.array([1, .60, .28]) if rng.random() < warm else np.array([.74, .87, 1.])
            c = c * rng.uniform(.18, 1.)**1.5 * 1.1
            lx, ly = rng.uniform(.2, .8), rng.uniform(.25, .4); g = .35 + .9 * np.exp(-(((xx - lx) / .35)**2 + ((yy - ly) / .4)**2))
            t = rng.random()
            if t < .35: g = g * np.where((xx < .12 + rng.uniform(.1, .5)) | (xx > .90 - rng.uniform(0, .25)), .30, 1)
            elif t < .55: g = g * (.55 + .45 * (np.sin(yy * py * 2.1) > 0)) * np.where(yy < rng.uniform(.3, .86), 1, 1.0)
            elif t < .65: g = g * .3
            im[j * py:(j + 1) * py, i * px:(i + 1) * px] = (g * glass)[..., None] * c
    Image.fromarray((np.clip(im, 0, 1)**(1 / 2.2) * 255).astype(np.uint8)).save(f'{D}/{name}.png')


def shops():
    """Lit ground floors: glazing bays, counters, pendant lamps, a sign band; nobody inside."""
    names = (('مقهى الخليج', (28, 14, 8), (255, 214, 160), (255, 190, 120)), ('صيدلية', (236, 240, 238), (20, 120, 70), (215, 232, 255)), ('مطعم البحر', (120, 18, 14), (255, 236, 214), (255, 176, 96)), ('مخبز', (246, 226, 190), (90, 44, 14), (255, 204, 140)))
    for k, (t, bg, fg, amb) in enumerate(names):
        W, H = 1600, 420; r = np.random.default_rng(50 + k); im = Image.new('RGB', (W, H), (6, 6, 7)); d = ImageDraw.Draw(im); a = np.array(amb) / 255
        y, x = np.mgrid[0:H, 0:W]; g = np.zeros((H, W)); 
        for q in range(9): cx = 90 + q * 178 + r.uniform(-20, 20); g += .55 * np.exp(-(((x - cx) / 90)**2 + ((y - 190) / 80)**2))
        g = (.22 + g) * np.clip((y - 110) / 40., 0, 1) * np.where(y > 330, .55, 1); im = Image.fromarray((np.clip(g[..., None] * a, 0, 1) * 235).astype(np.uint8)); d = ImageDraw.Draw(im)
        for q in range(26):
            cx = r.uniform(20, W - 20); w = r.uniform(18, 70); h = r.uniform(20, 90); s = r.uniform(.2, .55); d.rectangle([cx, 372 - h, cx + w, 372], fill=tuple(int(c * s) for c in amb))
        for q in range(9): cx = 90 + q * 178; d.ellipse([cx - 8, 160, cx + 8, 176], fill=(255, 246, 226)); d.line([cx, 110, cx, 160], fill=(40, 34, 28), width=2)
        for q in np.arange(0, W + 1, 200): d.rectangle([q - 5, 108, q + 5, H], fill=(16, 15, 15))
        d.rectangle([0, 372, W, H], fill=(18, 16, 15)); d.rectangle([0, 0, W, 108], fill=tuple(int(c * .8) for c in bg)); d.text((W / 2, 52), t, font=font('notosansarabic', 74, 700), fill=fg, anchor='mm')
        im.filter(ImageFilter.GaussianBlur(1.2)).save(f'{D}/shop{k}.png')


if __name__ == '__main__':
    shops()
    roundel(); plate(); carbon(); sign(); tyre(); road_macro()
    for k, (nx, ny, l, w) in enumerate(((14, 22, .20, .8), (22, 12, .24, .85), (10, 40, .22, .5), (30, 9, .28, .9))): windows(k, f'win{k}', nx, ny, l, w)

"""Arabian Gulf Street, Kuwait, at night in the rain: builds the whole world for Cycles."""
import bpy, os, math, numpy as np
from mathutils import Vector, Matrix
from bl import *
import geo, car, bake, motion as mo

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = lambda n: bpy.data.images.load(f'{HERE}/tex/{n}.png', check_existing=True)
WARM, COOL = mo.WARM, mo.COOL


# ------------------------------------------------------------------ materials
def drops(n, co, k=1.0, streak=False):
    """Rain beads baked as relief, box projected in car space (texture up = world up on the flanks)."""
    im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX('beads'); im.image.colorspace_settings.name = 'Non-Color'
    im.projection = 'BOX'; im.projection_blend = .15
    n.link(n.vmath('MULTIPLY', co, (1 / bake.BEAD_TILE,) * 3), im.inputs[0])
    return n.math('MULTIPLY', im.outputs[0], k) if k != 1. else im.outputs[0]


def objco(n):
    return n.t.nodes.new('ShaderNodeTexCoord').outputs['Object']


def bump(n, h, dist, strength=1.0, normal=None):
    b = n.t.nodes.new('ShaderNodeBump')
    n.link(h, b.inputs['Height']); b.inputs['Distance'].default_value = dist; b.inputs['Strength'].default_value = strength
    if normal is not None:
        n.link(normal, b.inputs['Normal'])
    return b.outputs[0]


def car_materials():
    M = {}
    n = N('paint'); co = objco(n)
    w = bump(n, drops(n, co, 1.0, True), .0030, .8)
    M['paint'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.76, .775, .79), Roughness=.32, Specular_IOR_Level=.4, Coat_Weight=1., Coat_Roughness=.015, Coat_IOR=1.55, Coat_Normal=w))

    n = N('carbon'); co = objco(n)
    im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX('carbon'); im.image.colorspace_settings.name = 'Non-Color'
    n.link(n.vmath('MULTIPLY', co, (1 / .044, 1 / .044, 1 / .044)), im.inputs[0])
    sep = n.t.nodes.new('ShaderNodeSeparateColor'); n.link(im.outputs[0], sep.inputs[0])
    warp, hgt, fib = sep.outputs
    base = n.mixc(warp, (.0045, .0047, .005), (.030, .031, .034))
    weave = bump(n, n.math('ADD', hgt, n.math('MULTIPLY', fib, .12)), .0012, .9)
    w = bump(n, drops(n, co, 1.0), .0035, .85)
    rough = n.ramp(warp, 0, 1, .42, .26)
    M['carbon'] = n.surf(n.node('BsdfPrincipled', Base_Color=base, Roughness=rough, Specular_IOR_Level=.9, Normal=weave, Coat_Weight=1., Coat_Roughness=.012, Coat_IOR=1.6, Coat_Normal=w))

    def glass(name, tint, amt):
        n = N(name); co = objco(n)
        nrm = bump(n, drops(n, co, 1.2, True), .0030, .9)
        fr = n.node('Fresnel', IOR=1.5, Normal=nrm)
        fr = n.math('ADD', n.math('MULTIPLY', fr, .97), .03)
        g = n.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.004, Normal=nrm)
        tr = n.node('MixShader', i0=amt, i1=n.node('BsdfTransparent', Color=tint), i2=n.node('BsdfPrincipled', Base_Color=(.004, .005, .006), Roughness=.2))
        return n.surf(n.node('MixShader', i0=fr, i1=tr, i2=g))
    M['glass'] = glass('glass', (.24, .27, .28), .35)
    n = N('clear'); nrm = bump(n, drops(n, objco(n), 1.), .003, .7)
    M['clear'] = n.surf(n.node('MixShader', i0=n.node('Fresnel', IOR=1.4, Normal=nrm), i1=n.node('BsdfTransparent'), i2=n.node('BsdfGlossy', Roughness=.01, Normal=nrm)))
    n = N('tail_cover'); nrm = bump(n, drops(n, objco(n), 1.), .003, .7)
    M['tail_cover'] = n.surf(n.node('MixShader', i0=n.node('Fresnel', IOR=1.45, Normal=nrm), i1=n.node('BsdfTransparent', Color=(.80, .07, .05)), i2=n.node('BsdfGlossy', Roughness=.01, Normal=nrm)))

    n = N('gloss_black'); nrm = bump(n, drops(n, objco(n), 1.), .003, .7)
    M['gloss_black'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.005, .005, .006), Roughness=.06, Normal=nrm))
    n = N('rim'); nrm = bump(n, drops(n, objco(n), 1.), .002, .5)
    M['rim'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.010, .010, .011), Roughness=.22, Specular_IOR_Level=.8, Coat_Weight=1., Coat_Roughness=.03, Coat_IOR=1.7, Coat_Normal=nrm))
    n = N('tyre'); co = objco(n)
    noise = n.node('TexNoise', Vector=co, Scale=260., Detail=3.)
    M['tyre'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.011, .011, .012), Roughness=.30, Specular_IOR_Level=.65, Normal=bump(n, noise, .0012, .35)))
    M['black'] = principled('black', (.003, .003, .003), .85, spec=.12)
    M['plastic'] = principled('plastic', (.010, .010, .011), .32)
    M['chrome'] = principled('chrome', (.62, .63, .66), .08, 1)
    M['chrome_dark'] = principled('chrome_dark', (.22, .22, .24), .16, 1)
    M['lamp_house'] = principled('lamp_house', (.018, .018, .020), .22)
    M['tail_house'] = principled('tail_house', (.09, .003, .003), .25)
    M['led_white'] = principled('led_white', emit=(.80, .90, 1), strength=26)
    M['led_beam'] = principled('led_beam', emit=(.82, .91, 1), strength=60)
    M['led_red'] = principled('led_red', emit=(1, .022, .010), strength=15)
    M['red_refl'] = principled('red_refl', (.35, .006, .006), .08, emit=(1, .02, .01), strength=.05)
    M['mirror_glass'] = principled('mirror_glass', (.7, .7, .72), .01, 1)
    M['leather'] = principled('leather', (.016, .014, .013), .5)
    M['steel'] = principled('steel', (.35, .35, .36), .25, 1)
    M['disc'] = principled('disc', (.38, .37, .36), .28, 1)
    M['caliper'] = principled('caliper', (.012, .035, .13), .25, coat=1)
    for nm, r in (('roundel', .15), ('plate', .4)):
        n = N(nm); im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX(nm)
        M[nm] = n.surf(n.node('BsdfPrincipled', Base_Color=im.outputs[0], Roughness=r, Coat_Weight=1. if nm == 'roundel' else 0.))
    for k in ('led_white', 'led_beam', 'led_red', 'red_refl'):
        M[k].cycles.emission_sampling = 'NONE'
    return M


def street_material():
    """Wet asphalt with painted lines, standing water and simulated raindrop ripples (texture look-ups only)."""
    n = N('road')
    P = n.t.nodes.new('ShaderNodeNewGeometry').outputs['Position']
    s = n.t.nodes.new('ShaderNodeSeparateXYZ'); n.link(P, s.inputs[0]); X, Y = s.outputs[0], s.outputs[1]
    big = n.node('TexNoise', Vector=n.vmath('MULTIPLY', P, (.16, .55, 0)), Scale=1., Detail=3., Roughness=.55)
    ruts = n.math('MULTIPLY', n.math('COSINE', n.math('MULTIPLY', Y, 2 * math.pi / 1.8)), .035)       # water sits in the wheel tracks
    water = n.ramp(n.math('ADD', big, ruts), .44, .59)

    def img(name, tile, rot=0.):
        im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX(name); im.image.colorspace_settings.name = 'Non-Color'
        n.link(n.vmath('MULTIPLY', P, (1 / tile, 1 / tile, 0)), im.inputs[0])
        q = n.t.nodes.new('ShaderNodeSeparateColor'); n.link(im.outputs[0], q.inputs[0])
        return im, q.outputs
    _, A = img('asphalt', bake.ASP_TILE)
    _, B = img('asphalt', bake.ASP_TILE * 5.3)
    ri, R = img('ripples/0000', bake.RIP_TILE); ri.name = 'RIPPLE'

    def band(v, c, w):
        return n.math('LESS_THAN', n.math('ABSOLUTE', n.math('SUBTRACT', v, c)), w)
    dash = n.math('LESS_THAN', n.math('FLOORED_MODULO', X, 9.0), 3.6)
    white = n.math('MULTIPLY', band(n.math('ABSOLUTE', Y), 1.8, .075), dash)
    white = n.math('MAXIMUM', white, band(Y, -5.15, .075))
    yellow = band(Y, 5.15, .075)
    wear = n.ramp(n.math('ADD', n.math('MULTIPLY', B[2], .6), n.math('MULTIPLY', A[2], .5)), .10, .34, .30, 1.)
    white, yellow = n.math('MULTIPLY', white, wear), n.math('MULTIPLY', yellow, wear)
    paint = n.math('MAXIMUM', white, yellow)
    asph = n.mixc(A[2], (.010, .0105, .012), (.040, .040, .041))
    col = n.mixc(yellow, n.mixc(white, asph, (.62, .62, .61)), (.60, .37, .04))
    dry = n.math('SUBTRACT', 1., water)

    def nrm(ax, ay, k, bx=None, by=None, kb=None):
        """World-space normal of a flat road from packed slopes."""
        f = lambda v: n.math('MULTIPLY', n.math('SUBTRACT', v, .498), 2.)
        x, y = n.math('MULTIPLY', f(ax), k), n.math('MULTIPLY', f(ay), k)
        if bx is not None:
            x, y = n.math('ADD', x, n.math('MULTIPLY', f(bx), kb)), n.math('ADD', y, n.math('MULTIPLY', f(by), kb))
        return n.vmath('NORMALIZE', n.node('CombineXYZ', X=x, Y=y, Z=1.))
    ka = n.math('MULTIPLY', n.math('SUBTRACT', 1., n.math('MULTIPLY', paint, .55)), .55)
    nb = nrm(A[0], A[1], ka)
    nc = nrm(R[0], R[1], n.ramp(water, 0., 1., .035, .115), A[0], A[1], n.math('MULTIPLY', n.math('MULTIPLY', dry, ka), .42))
    return n.surf(n.node('BsdfPrincipled', Base_Color=col, Roughness=n.math('ADD', n.math('MULTIPLY', dry, .22), .16), Normal=nb, Coat_Weight=n.math('ADD', n.math('MULTIPLY', water, .40), .60),
                         Coat_Roughness=n.math('ADD', n.math('MULTIPLY', dry, .11), .022), Coat_IOR=1.36, Coat_Normal=nc))


def emis(name, col, s, sample=False):
    n = N(name)
    m = n.surf(n.node('Emission', Color=col, Strength=s))
    m.cycles.emission_sampling = 'AUTO' if sample else 'NONE'
    return m


# ------------------------------------------------------------------ props
def coll(name, link=False):
    c = bpy.data.collections.new(name)
    if link:
        bpy.context.scene.collection.children.link(c)
    return c


def inst(c, loc, rz=0., s=1.):
    o = bpy.data.objects.new('i_' + c.name, None)
    o.instance_type = 'COLLECTION'; o.instance_collection = c
    o.location = loc; o.rotation_euler = (0, 0, rz); o.scale = (s, s, s)
    bpy.context.scene.collection.objects.link(o)
    return o


def cyl(p0, p1, r0, r1=None, n=14):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    m = geo.tube(np.stack([p0, p0 * .5 + p1 * .5, p1]), [0, .3, 1] if abs((p1 - p0)[2]) < 1e-3 else [1, 0, 0], r0, r0, n=n)
    if r1 is not None:
        t = np.clip(((m.V - p0) @ (p1 - p0)) / ((p1 - p0) @ (p1 - p0)), 0, 1)[:, None]
        ax = p0 + t * (p1 - p0)
        m.V = ax + (m.V - ax) * (1 + t * (r1 / r0 - 1))
    return m


def palm(seed, c, mats):
    rng = np.random.default_rng(seed)
    H = 6.4 + rng.uniform(-.5, .9)
    z = np.linspace(0, H, 60)
    lean = rng.uniform(-.25, .25, 2)
    path = np.stack([lean[0] * (z / H)**2, lean[1] * (z / H)**2, z], 1)
    tr = geo.tube(path, [1, 0, 0], .19, .19, n=16)
    k = 1 + .10 * np.abs(np.sin(tr.V[:, 2] * 9.)) + .35 * np.exp(-tr.V[:, 2] / .4)
    ax = np.stack([np.interp(tr.V[:, 2], z, path[:, 0]), np.interp(tr.V[:, 2], z, path[:, 1]), tr.V[:, 2]], 1)
    tr.V = ax + (tr.V - ax) * k[:, None]
    mesh_obj(f'trunk{seed}', tr, mats['trunk'], c)
    top = path[-1]
    V, F, Nn = [], [], []
    for i in range(34):
        az = i * 2.39996 + rng.uniform(-.1, .1)
        el = np.deg2rad(75 - 105 * (i / 34)**.9 + rng.uniform(-6, 6))
        L = 2.7 + rng.uniform(-.3, .4)
        s = np.linspace(0, 1, 34)
        ang = el - 1.25 * s**1.4
        ds = L / 33
        r = np.cumsum(np.cos(ang)) * ds; zz = np.cumsum(np.sin(ang)) * ds
        p = top + np.stack([r * np.cos(az), r * np.sin(az), zz], 1)
        tg = np.gradient(p, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        sd = np.array([-np.sin(az), np.cos(az), 0.])
        up = np.cross(tg, sd); up *= np.sign(up[:, 2:3] + 1e-9)
        for j in range(3, 34):
            w = .52 * np.sin(np.pi * (.12 + .86 * s[j]))**.8
            for sg in (-1, 1):
                d = sd * sg * .80 + tg[j] * .55 - up[j] * .22 + rng.normal(0, .06, 3); d /= np.linalg.norm(d)
                q = p[j]; b = len(V); hw = tg[j] * .020
                V += [q - hw, q + hw, q + d * w * .6 + hw * .7 - [0, 0, .02], q + d * w * .6 - hw * .7 - [0, 0, .02], q + d * w - [0, 0, .09 * w / .5]]
                nn = np.cross(tg[j], d); nn = nn / np.linalg.norm(nn); nn *= np.sign(nn[2] + 1e-9)
                Nn += [nn] * 5
                F += [[b, b + 1, b + 2], [b, b + 2, b + 3], [b + 3, b + 2, b + 4]]
    mesh_obj(f'fronds{seed}', geo.M(np.array(V), np.array(F), {'n': np.array(Nn)}), mats['frond'], c)
    # fairy lights wound around the trunk
    th = np.linspace(0, 2 * np.pi * 13, 150)
    zz = np.linspace(.35, H - .5, 150)
    a = np.stack([np.interp(zz, z, path[:, 0]) + .225 * np.cos(th), np.interp(zz, z, path[:, 1]) + .225 * np.sin(th), zz], 1)
    b = [geo.superellipsoid(q, [.017] * 3, 1, 1, 6, 9) for q in a]
    mesh_obj(f'fairy{seed}', geo.join(b), mats['fairy'], c)


def spot(name, loc, d, e, col, half, blend, radius, link=None, parent=None):
    l = bpy.data.lights.new(name, 'SPOT'); l.energy = e; l.color = col; l.spot_size = 2 * half; l.spot_blend = blend; l.shadow_soft_size = radius
    o = bpy.data.objects.new(name, l); o.location = loc
    o.rotation_euler = Vector(d).to_track_quat('-Z', 'Y').to_euler()
    (link or bpy.context.scene.collection).objects.link(o)
    if parent:
        o.parent = parent
    return o


def quad(name, c, ux, uy, mat, collc=None):
    c, ux, uy = (np.asarray(a, float) for a in (c, ux, uy))
    V = np.array([c - ux - uy, c + ux - uy, c + ux + uy, c - ux + uy])
    nn = np.cross(ux, uy); nn = nn / np.linalg.norm(nn)
    return mesh_obj(name, geo.M(V, [[0, 1, 2], [0, 2, 3]], {'n': np.tile(nn, (4, 1))}), mat, collc, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))


def disc(name, c, nrm, r, mat, parent=None, up=(0, 0, 1)):
    nrm = geo.unit(np.asarray(nrm, float)); ux = geo.unit(np.cross(up, nrm)); uy = np.cross(nrm, ux)
    th = np.linspace(0, 2 * np.pi, 49)[:-1]
    rr = np.linspace(0, 1, 6)[1:]
    V, U = [np.zeros(3) + nrm * .004], [[.5, .5]]
    for q in rr:
        for a in th:
            V.append(ux * np.cos(a) * r * q + uy * np.sin(a) * r * q + nrm * .004 * (1 - q**2)); U.append([.5 + .5 * q * np.cos(a), .5 + .5 * q * np.sin(a)])
    F = [[0, 1 + i, 1 + (i + 1) % 48] for i in range(48)]
    for k in range(4):
        a, b = 1 + k * 48, 1 + (k + 1) * 48
        for i in range(48):
            j = (i + 1) % 48; F += [[a + i, b + i, b + j], [a + i, b + j, a + j]]
    o = mesh_obj(name, geo.M(np.array(V) + c + nrm * .002, F, {'n': np.tile(nrm, (len(V), 1))}), mat, uv=np.array(U))
    if parent:
        o.parent = parent
    return o


# ------------------------------------------------------------------ world
def build_street():
    sc = bpy.context.scene
    x0, x1 = -320., 1400.
    mid, half = (x0 + x1) / 2, (x1 - x0) / 2
    road = street_material()
    quad('road', [mid, 0, 0], [half, 0, 0], [0, 5.55, 0], road)
    quad('road2', [mid, 15.4, 0], [half, 0, 0], [0, 5.6, 0], road)
    kerb = principled('kerb', (.10, .10, .095), .35, coat=.6, coat_rough=.12)
    n = N('pave'); P = n.t.nodes.new('ShaderNodeNewGeometry').outputs['Position']
    br = n.t.nodes.new('ShaderNodeTexBrick'); n.link(n.vmath('MULTIPLY', P, (1, 1, 0)), br.inputs['Vector'])
    br.inputs['Scale'].default_value = 2.2; br.inputs['Color1'].default_value = (.055, .045, .038, 1); br.inputs['Color2'].default_value = (.085, .066, .052, 1); br.inputs['Mortar'].default_value = (.02, .02, .02, 1)
    pave = n.surf(n.node('BsdfPrincipled', Base_Color=br.outputs[0], Roughness=.35, Coat_Weight=.8, Coat_Roughness=.10))
    soil = principled('soil', (.012, .016, .008), .9)
    B = lambda nm, y0, y1, z, m: mesh_obj(nm, geo.box([mid, (y0 + y1) / 2, z / 2], [half, (y1 - y0) / 2, z / 2]), m)
    B('kerb_r', -5.85, -5.55, .15, kerb); B('walk', -14.2, -5.85, .15, pave)
    B('kerb_m1', 5.55, 5.85, .16, kerb); B('median', 5.85, 9.5, .14, soil); B('kerb_m2', 9.5, 9.8, .16, kerb)
    B('kerb_l', 21., 21.3, .15, kerb); B('walk_l', 21.3, 27., .15, pave)
    quad('ground_l', [mid, 80, -.02], [half, 0, 0], [0, 54, 0], soil)

    # sea
    n = N('sea'); P = n.t.nodes.new('ShaderNodeNewGeometry').outputs['Position']
    w = n.node('TexNoise', Vector=n.vmath('MULTIPLY', P, (.35, .8, 0)), Scale=1., Detail=5.)
    sea = n.surf(n.node('BsdfPrincipled', Base_Color=(.002, .005, .007), Roughness=.10, Normal=bump(n, w, .9, .9)))
    quad('sea', [900, -1010, -1.6], [2600, 0, 0], [0, 995, 0], sea)
    # promenade wall and rail
    wall = principled('wall', (.17, .155, .135), .45)
    B('seawall', -14.7, -14.2, .62, wall)
    steel = principled('rail', (.20, .21, .22), .25, 1)
    mesh_obj('rail', geo.box([mid, -14.45, 1.08], [half, .025, .025]), steel)
    c = coll('post'); mesh_obj('post_', cyl([0, -14.45, .6], [0, -14.45, 1.08], .02), steel, c)
    for x in np.arange(mo.X_MIN, mo.X_MAX, 1.8):
        inst(c, (x, 0, 0))

    # raised reflective road studs
    stud = principled('stud', (.5, .5, .48), .3)
    ref = emis('stud_r', (1, .93, .80), 1.6)
    c = coll('stud')
    mesh_obj('stud_', geo.box([0, 0, .009], [.05, .05, .009]), stud, c)
    for sx in (-1, 1):
        quad('stud_l', [sx * .051, 0, .010], [0, .038, 0], [0, 0, .005], ref, c)
    for x in np.arange(-306., 900., 9.0):
        for y in (1.8, -1.8):
            inst(c, (x + 6.3, y, 0))
        for y in (4.95, -4.95):
            inst(c, (x + 1.8, y, 0))

    # lamps: twin arm poles in the median, short lanterns on the promenade
    pole = principled('pole', (.06, .062, .066), .35, .6)
    head_w, head_c = emis('lamp_warm', WARM, 420), emis('lamp_cool', COOL, 95)
    far_w = emis('lamp_far', WARM, 420)
    H, A = mo.LAMP_H, mo.LAMP_ARM
    c = coll('lamp')
    mesh_obj('lp', cyl([0, 0, 0], [0, 0, H - .3], .11, .06), pole, c)
    for sg in (-1, 1):
        arm = np.stack([np.zeros(16), sg * A * np.linspace(0, 1, 16), H - .3 + .35 * np.sin(np.linspace(0, 1, 16) * np.pi / 2)], 1)
        mesh_obj('la', geo.tube(arm, [0, 0, 1], .035, .035, n=8), pole, c)
        mesh_obj('lh', geo.superellipsoid([0, sg * (A + .25), H + .08], [.16, .40, .06], .6, .6, 12, 20), pole, c)
        quad('le', [0, sg * (A + .25), H + .015], [0, .30, 0], [.11, 0, 0], head_w, c)
    for x in np.r_[mo.LAMPS, np.arange(mo.LAMPS[-1] + mo.LAMP_DX, 1200, mo.LAMP_DX)]:
        inst(c, (x, mo.LAMP_Y, .14))
    c = coll('prom')
    h = mo.PROM_H
    mesh_obj('pp', cyl([0, 0, 0], [0, 0, h], .055, .04), pole, c)
    mesh_obj('pc', geo.superellipsoid([0, 0, h + .30], [.20, .20, .035], .8, 1., 10, 20), pole, c)
    mesh_obj('pg', geo.superellipsoid([0, 0, h + .12], [.10, .10, .13], 1., 1., 14, 20), head_c, c)
    for x in np.r_[mo.PROMS, np.arange(mo.PROMS[-1] + mo.PROM_DX, 900, mo.PROM_DX)]:
        inst(c, (x, mo.PROM_Y - 4.2, .15))

    # palms
    mats = {'trunk': principled('trunk', (.055, .038, .024), .75), 'fairy': emis('fairy', (1, .60, .24), 26),
            'frond': principled('frond', (.018, .040, .012), .38, spec=.6)}
    ps = []
    for k in range(3):
        c = coll(f'palm{k}'); palm(k + 3, c, mats); ps.append(c)
    rng = np.random.default_rng(5)
    for i, x in enumerate(np.arange(mo.X_MIN - 60, 900., 9.0)):
        inst(ps[rng.integers(3)], (x + rng.uniform(-.8, .8), -7.6, .15), rng.uniform(0, 6.28), rng.uniform(.9, 1.12))
        if i % 3 != 1:
            inst(ps[rng.integers(3)], (x + 4.5 + rng.uniform(-.8, .8), mo.LAMP_Y, .14), rng.uniform(0, 6.28), rng.uniform(.8, 1.0))

    # city side: towers with lit windows
    wins = []
    for k in range(4):
        n = N(f'win{k}'); im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX(f'win{k}'); im.interpolation = 'Closest'
        em = n.node('Emission', Color=im.outputs[0], Strength=2.4)
        m = n.surf(n.node('AddShader', i0=em, i1=n.node('BsdfPrincipled', Base_Color=(.05, .047, .043), Roughness=.35)))
        m.cycles.emission_sampling = 'NONE'; wins.append(m)
    dims = [(18, 58), (30, 40), (16, 96), (40, 30)]
    x = -320.
    rng = np.random.default_rng(11)
    dark = principled('bdark', (.03, .03, .032), .6)
    i = 0
    while x < 1300:
        k = rng.integers(4); w, hh = dims[k]; w *= rng.uniform(.85, 1.15); hh *= rng.uniform(.7, 1.2); d = rng.uniform(14, 24); y = rng.uniform(31, 44)
        quad(f'bf{i}', [x + w / 2, y, hh / 2], [-w / 2, 0, 0], [0, 0, hh / 2], wins[k])
        for sx in (-1, 1):
            quad(f'bs{i}{sx}', [x + w / 2 + sx * w / 2, y + d / 2, hh / 2], [0, sx * d / 2, 0], [0, 0, hh / 2], wins[(k + 1) % 4])
        x += w + rng.uniform(2, 16); i += 1
    # skyline across the bay
    for i in range(46):
        a = rng.uniform(-1, 1); xx = 1750 + a * 330; yy = -520 - i * 21 + rng.uniform(-10, 10); w = rng.uniform(22, 44); hh = rng.uniform(40, 210) * np.exp(-((i - 14) / 17)**2) + 24
        quad(f'sk{i}', [xx, yy, hh / 2], [0, -w / 2, 0], [0, 0, hh / 2], wins[2])
    for i in range(60):       # far shore seen from the promenade
        xx = -500 + i * 36; hh = rng.uniform(14, 62)
        quad(f'sh{i}', [xx, -1500 + rng.uniform(-60, 60), hh / 2], [16, 0, 0], [0, 0, hh / 2], wins[rng.integers(4)])

    kuwait_towers(mo.TOWERS[0], mo.TOWERS[1])

    # roadside sign
    n = N('sign'); im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX('sign')
    sg = n.surf(n.node('BsdfPrincipled', Base_Color=im.outputs[0], Roughness=.4, Emission_Color=im.outputs[0], Emission_Strength=.55))
    sg.cycles.emission_sampling = 'NONE'
    quad('sign', [mo.SIGN_X, -7.55, 3.55], [0, -1.30, 0], [0, 0, .73], sg)
    quad('signb', [mo.SIGN_X + .03, -7.55, 3.55], [0, 1.30, 0], [0, 0, .73], pole)
    for y in (-6.8, -8.3):
        mesh_obj('sp', cyl([mo.SIGN_X + .08, y, .1], [mo.SIGN_X + .08, y, 4.2], .045), pole)

    # real lights near the action; each has a matching emissive head
    lc = coll('lights', True)
    for x in mo.LAMPS[(mo.LAMPS > -70) & (mo.LAMPS < 420)]:
        for s_ in (-1, 1):
            spot('L', (x, mo.LAMP_Y + s_ * (A + .25), H + .12), (0, s_ * -.10 if s_ > 0 else -.16, -1), 5200 if s_ < 0 else 3200, WARM, np.deg2rad(72), .55, .22, lc)
    for x in mo.PROMS[(mo.PROMS > -40) & (mo.PROMS < 330)]:
        l = bpy.data.lights.new('P', 'POINT'); l.energy = 170; l.color = COOL; l.shadow_soft_size = .11
        o = bpy.data.objects.new('P', l); o.location = (x, mo.PROM_Y - 4.2, .15 + h - .06); lc.objects.link(o)

    # overcast sky: city glow at the horizon, cloud structure above
    wd = bpy.data.worlds.new('sky'); sc.world = wd; wd.use_nodes = True; t = wd.node_tree; t.nodes.clear()
    class W_(N):
        def __init__(s): s.t = t
    n = W_()
    d = n.t.nodes.new('ShaderNodeTexCoord').outputs['Generated']
    s = n.t.nodes.new('ShaderNodeSeparateXYZ'); n.link(d, s.inputs[0]); z = s.outputs[2]
    cl = n.node('TexNoise', Vector=n.vmath('DIVIDE', d, n.node('CombineXYZ', X=n.math('ADD', n.math('ABSOLUTE', z), .25), Y=n.math('ADD', n.math('ABSOLUTE', z), .25), Z=1.)), Scale=1.7, Detail=6., Roughness=.6)
    g = n.math('POWER', n.math('SUBTRACT', 1., n.math('ABSOLUTE', z), clamp=True), 5.)
    c1 = n.mixc(g, (.009, .015, .027), (.066, .058, .056))
    c2 = n.mixc(n.ramp(cl, .35, .72), c1, n.mixc(g, (.026, .034, .050), (.092, .078, .070)))
    bg = n.node('Background', Color=c2, Strength=.62)
    o = t.nodes.new('ShaderNodeOutputWorld'); t.links.new(bg, o.inputs[0])


def kuwait_towers(X, Y):
    """The three towers: main (187 m, two spheres), water tower (147 m), lighting needle (113 m)."""
    def lit(name, a, b, dots=False, strength=1.):
        n = N(name); g = n.t.nodes.new('ShaderNodeNewGeometry')
        s = n.t.nodes.new('ShaderNodeSeparateXYZ'); n.link(g.outputs['Normal'], s.inputs[0])
        f = n.ramp(s.outputs[2], .65, -1., .25, 1.)
        side = n.ramp(s.outputs[0], .6, -1., .35, 1.)
        col = n.node('Emission', Color=a, Strength=1.) if False else None
        c = a
        if dots:
            v = n.t.nodes.new('ShaderNodeTexVoronoi'); v.voronoi_dimensions = '3D'
            n.link(g.outputs['Position'], v.inputs['Vector']); v.inputs['Scale'].default_value = .55; v.inputs['Randomness'].default_value = .25
            sepc = n.t.nodes.new('ShaderNodeSeparateColor'); n.link(v.outputs['Color'], sepc.inputs[0])
            c = n.mixc(n.ramp(v.outputs['Distance'], .55, .40), b, n.mixc(sepc.outputs[0], a, (.35, .95, 1.)))
        return n.surf(n.node('Emission', Color=c, Strength=n.math('MULTIPLY', n.math('MULTIPLY', f, side), strength)))
    disc_ = lit('kt_sphere', (.02, .42, .72), (.02, .07, .12), True, 1.5)
    conc = lit('kt_shaft', (.62, .70, .80), (0, 0, 0), False, .62)
    spike = lit('kt_spike', (.80, .55, .32), (0, 0, 0), False, .8)
    for m in (disc_, conc, spike):
        m.cycles.emission_sampling = 'NONE'

    def shaft(x, y, H, r0, r1, m):
        prof = np.array([(r0 * (1 - t) + r1 * t, H * t) for t in np.linspace(0, 1, 40)])
        a = geo.revolve(prof, 40); a.V = a.V[:, [0, 2, 1]] + [x, y, 0]; a.A['n'] = a.A['n'][:, [0, 2, 1]]
        if (a.A['n'][:, :2] * (a.V[:, :2] - [x, y])).sum() < 0:
            a.A['n'] *= -1
        mesh_obj('kt', a, m)

    def ball(x, y, z, r):
        mesh_obj('kb', geo.superellipsoid([x, y, z], [r, r, r], 1., 1., 48, 64), disc_)
    shaft(X, Y, 150, 9.5, 2.6, conc); shaft(X, Y, 187, 1.8, .25, spike); ball(X, Y, 80, 16.5); ball(X, Y, 122, 9.6)
    x, y = X - 46, Y + 58
    shaft(x, y, 120, 8.5, 2.2, conc); shaft(x, y, 147, 1.6, .25, spike); ball(x, y, 84, 15.5)
    shaft(X + 40, Y + 104, 113, 5.0, .4, conc)
    for a, b in ((X, Y), (x, y)):       # red beacons
        mesh_obj('kr', geo.superellipsoid([a, b, 148 if b == y else 188], [.9] * 3, 1, 1, 8, 10), emis('beacon', (1, .05, .03), 20))


def build_car(M):
    root = bpy.data.objects.new('CAR', None); bpy.context.scene.collection.objects.link(root)
    parts = car.build()
    for k, v in parts.items():
        if k[0] != '_':
            mesh_obj('car_' + k, v[0], M[v[1]]).parent = root
    for p, nn, r in parts['_emblems']:
        disc('emblem', p, nn, r, M['roundel'], root)
    for i, (p, nn) in enumerate(parts['_plates']):
        ux = geo.unit(np.cross([0, 0, 1], nn)); uy = np.cross(nn, ux)
        quad(f'plate{i}', p + nn * .010, ux * .26, uy * .055, M['plate']).parent = root
        q = geo.box([0, 0, 0], [.004, .268, .062]); R = np.stack([nn, ux, uy], 1)
        mesh_obj(f'plateb{i}', geo.M(q.V @ R.T + p + nn * .004, q.F, {'n': q.A['n'] @ R.T}), M['plastic']).parent = root
    # model badge
    cu = bpy.data.curves.new('badge', 'FONT'); cu.body = '435i'; cu.size = .066; cu.extrude = .0022; cu.bevel_depth = .0006
    cu.font = bpy.data.fonts.load('/usr/local/share/fonts/manar-arabic/rubik.ttf'); cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.space_character = 1.12
    cu.materials.append(M['chrome'])
    b = bpy.data.objects.new('badge', cu); bpy.context.scene.collection.objects.link(b)
    p, nn = parts['_badge']; ux = geo.unit(np.cross([0, 0, 1], nn)); uy = np.cross(nn, ux)
    b.matrix_world = Matrix(np.vstack([np.column_stack([ux, uy, nn, p + nn * .003]), [0, 0, 0, 1]]).tolist()); b.parent = root

    wheels = []
    W, Bk = car.wheel(), car.brake()
    for x, yy in ((car.XF, car.YF), (car.XR, car.YR)):
        for sg in (1, -1):
            hub = bpy.data.objects.new('hub', None); bpy.context.scene.collection.objects.link(hub); hub.parent = root; hub.location = (x, sg * yy, car.RT)
            wheels.append(hub)
            for k, (m, mat) in W.items():
                q = m if sg > 0 else m.mirror()
                if k == 'cap':
                    disc('cap', np.array([x, sg * (yy + .0845), car.RT]), (0, sg, 0), .033, M['roundel'], root); continue
                mesh_obj('w_' + k, q, M[mat]).parent = hub
            for k, (m, mat) in Bk.items():
                q = geo.M(m.V.copy(), m.F, dict(m.A)); q = q if sg > 0 else q.mirror(); q.V = q.V + [x, sg * yy, car.RT]
                mesh_obj('b_' + k, q, M[mat]).parent = root

    hp, hd, ha = mo.headlights()
    for i, p in enumerate(hp):
        spot(f'HL{i}', p + [.19, 0, 0], (1, 0, -.045), 1500, COOL, np.deg2rad(38), 1., .035, parent=root).scale = (1, .30, 1)
    for s in (1, -1):       # tail glow on the wet road
        l = bpy.data.lights.new('TL', 'AREA'); l.shape = 'RECTANGLE'; l.size = .42; l.size_y = .14; l.energy = 9; l.color = (1, .03, .015)
        o = bpy.data.objects.new('TL', l); o.location = (-2.50, s * .58, .84); o.rotation_euler = Vector((-1, 0, -.25)).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.scene.collection.objects.link(o); o.parent = root; o.visible_glossy = False; o.visible_camera = False
    l = bpy.data.lights.new('PL', 'AREA'); l.size = .3; l.energy = .8; l.color = (1, .95, .9)
    o = bpy.data.objects.new('PL', l); o.location = (-2.52, 0, .90); o.rotation_euler = Vector((.45, 0, -1)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.collection.objects.link(o); o.parent = root; o.visible_glossy = False; o.visible_camera = False
    # travelling strip light on the driver side: shapes the black wheels and the flank, very low
    l = bpy.data.lights.new('RIG', 'AREA'); l.shape = 'RECTANGLE'; l.size = 7.5; l.size_y = .45; l.energy = 85; l.color = (.60, .78, 1)
    o = bpy.data.objects.new('RIG', l); o.location = (-.3, 4.6, 2.9); o.rotation_euler = (Vector((0, .5, .4)) - Vector((-.3, 4.6, 2.9))).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.collection.objects.link(o); o.parent = root; o.visible_camera = False
    return root, wheels


def animate(root, wheels, cam, frames):
    """Keys on every frame with linear interpolation: motion comes straight from motion.py."""
    root.rotation_mode = 'XYZ'
    f0, f1 = frames
    for f in range(f0 - 1, f1 + 2):
        t = f / mo.FPS
        x, h, p, r = mo.car_pose(t)
        root.location = (x, 0, h); root.rotation_euler = (r, p, 0)
        root.keyframe_insert('location', frame=f); root.keyframe_insert('rotation_euler', frame=f)
        for w in wheels:
            for e in (-.24, .24):
                w.rotation_euler = (0, x / mo.RT + e * mo.BLUR_STEP, 0); w.keyframe_insert('rotation_euler', index=1, frame=f + e)
        pos, tgt, foc, fd, fs = mo.camera(t)
        cam.location = pos
        cam.rotation_mode = 'QUATERNION'
        q = (Vector(tgt) - Vector(pos)).to_track_quat('-Z', 'Y')
        if f > f0 - 1 and q.dot(animate.last) < 0:
            q.negate()
        animate.last = q.copy()
        cam.rotation_quaternion = q
        cam.data.lens = foc; cam.data.dof.focus_distance = fd; cam.data.dof.aperture_fstop = fs
        cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_quaternion', frame=f)
        cam.data.keyframe_insert('lens', frame=f); cam.data.dof.keyframe_insert('focus_distance', frame=f); cam.data.dof.keyframe_insert('aperture_fstop', frame=f)
    for a in bpy.data.actions:
        for lay in a.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves:
                        for k in fc.keyframe_points:
                            k.interpolation = 'LINEAR'


def set_time(f):
    """Per-frame data that is not keyframed: the ripple map."""
    nd = bpy.data.materials['road'].node_tree.nodes['RIPPLE']
    old = nd.image
    nd.image = TEX(f'ripples/{f:04d}'); nd.image.colorspace_settings.name = 'Non-Color'
    if old and old is not nd.image:
        bpy.data.images.remove(old)


def build(res=(720, 1280), spp=32, frames=(0, mo.NF - 1), threads=0):
    sc = reset()
    M = car_materials()
    build_street()
    root, wheels = build_car(M)
    cam = bpy.data.objects.new('CAM', bpy.data.cameras.new('CAM')); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.sensor_fit = 'VERTICAL'; cam.data.sensor_height = 36; cam.data.dof.use_dof = True; cam.data.clip_end = 5000; cam.data.clip_start = .02
    cam.data.dof.aperture_blades = 9
    animate(root, wheels, cam, frames)
    r = sc.render
    r.engine = 'CYCLES'; r.fps = mo.FPS; sc.frame_start, sc.frame_end = frames
    r.resolution_x, r.resolution_y = res; r.resolution_percentage = 100
    r.use_motion_blur = True; r.motion_blur_shutter = mo.SHUTTER; r.motion_blur_position = 'CENTER'
    r.use_persistent_data = True
    c = sc.cycles
    c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.adaptive_min_samples = max(8, spp // 3)
    c.max_bounces = 6; c.diffuse_bounces = 1; c.glossy_bounces = 3; c.transmission_bounces = 2; c.transparent_max_bounces = 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4.; c.sample_clamp_direct = 0.
    c.use_light_tree = True; c.blur_glossy = .5
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'FAST'
    c.use_animated_seed = True if hasattr(c, 'use_animated_seed') else None
    sc.view_layers[0].use_pass_mist = True
    ms = sc.world.mist_settings; ms.start = 0.; ms.depth = 250.; ms.falloff = 'LINEAR'
    if threads:
        r.threads_mode = 'FIXED'; r.threads = threads
    return sc

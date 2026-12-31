"""Materials. Car space = object space of the car meshes; street materials read world position."""
import bpy, os, math, numpy as np
from bl import *
import bake, motion as mo

HERE = os.path.dirname(os.path.abspath(__file__))


def TEX(n, data=True):
    n = n if '.' in n else n + '.png'
    im = bpy.data.images.load(f'{HERE}/tex/{n}', check_existing=True)
    im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
    return im


def objco(n):
    return n.t.nodes.new('ShaderNodeTexCoord').outputs['Object']


def geom(n, what='Position'):
    return n.t.nodes.new('ShaderNodeNewGeometry').outputs[what]


def xyz(n, v):
    s = n.t.nodes.new('ShaderNodeSeparateXYZ'); n.link(v, s.inputs[0]); return s.outputs


def rgb(n, v):
    s = n.t.nodes.new('ShaderNodeSeparateColor'); n.link(v, s.inputs[0]); return s.outputs


def tex(n, name, vec, data=True, box=None, interp='Linear', label=None):
    im = n.t.nodes.new('ShaderNodeTexImage'); im.image = TEX(name, data); im.interpolation = interp
    if box is not None:
        im.projection = 'BOX'; im.projection_blend = box
    if label:
        im.name = label
    n.link(vec, im.inputs[0])
    return im.outputs[0]


def bump(n, h, dist, strength=1.0, normal=None):
    b = n.t.nodes.new('ShaderNodeBump')
    n.link(h, b.inputs['Height']); b.inputs['Distance'].default_value = dist; n.link(strength, b.inputs['Strength'])
    if normal is not None:
        n.link(normal, b.inputs['Normal'])
    return b.outputs[0]


def beads(n, co):
    return tex(n, 'beads', n.vmath('MULTIPLY', co, (1 / bake.BEAD_TILE,) * 3), box=.15)


def shadow_ray(n):
    return n.t.nodes.new('ShaderNodeLightPath').outputs['Is Shadow Ray']


def noise(n, co, scale, detail=3., rough=.5, stretch=(1, 1, 1)):
    return n.node('TexNoise', Vector=n.vmath('MULTIPLY', co, stretch), Scale=scale, Detail=detail, Roughness=rough)


def road_film(n, co):
    """Grime thrown up by the wheels: 0 clean, 1 dirty. Heavier low down and behind each arch, broken up by run-off."""
    X, Y, Z = xyz(n, co)
    low = n.ramp(Z, .62, .20)
    arch = 0.
    for xc in (1.405, -1.405):
        d = n.vmath('LENGTH', n.node('CombineXYZ', X=n.math('MULTIPLY', n.math('SUBTRACT', X, xc - .10), .80), Y=0., Z=n.math('SUBTRACT', Z, .331)))
        arch = n.math('MAXIMUM', arch, n.ramp(d, .62, .38))
    side = n.ramp(n.math('ABSOLUTE', Y), .55, .80)
    runs = noise(n, co, 1., 4., .6, (42., 42., 5.))
    cl = noise(n, co, 9., 5., .62)
    k = n.math('ADD', n.math('MULTIPLY', low, .10), n.math('MULTIPLY', n.math('MULTIPLY', arch, side), .20))
    return n.math('MULTIPLY', n.math('MULTIPLY', k, n.ramp(runs, .28, .66, .25, 1.)), n.ramp(cl, .25, .70, .35, 1.), clamp=True)


def car_materials():
    M = {}
    # Alpine White: pigmented dielectric base under clear lacquer with orange peel, wash marks and road film
    n = N('paint'); co = objco(n)
    peel = noise(n, co, 170., 1.)
    scr = noise(n, co, 1., 2., .5, (900., 60., 900.))
    film = road_film(n, co)
    cn = bump(n, peel, .00016, .55)
    cn = bump(n, scr, .000020, .5, cn)
    cn = bump(n, beads(n, co), .0024, .55, cn)
    M['paint'] = n.surf(n.node('BsdfPrincipled', Base_Color=n.mixc(film, (.775, .785, .795), (.20, .185, .165)), Metallic=0., IOR=1.5, Specular_IOR_Level=.35,
                               Roughness=n.math('ADD', n.math('MULTIPLY', film, .35), .34), Coat_Weight=1., Coat_IOR=1.5,
                               Coat_Roughness=n.math('ADD', n.math('ADD', n.math('MULTIPLY', film, .22), n.ramp(noise(n, co, 6., 4.), .3, .7, .0, .03)), .080), Coat_Normal=cn))
    M['paint_far'] = M['paint']

    # 2x2 twill, 2 mm tows, resin coat
    n = N('carbon'); co = objco(n)
    warp, hgt, fib = rgb(n, tex(n, 'carbon', n.vmath('MULTIPLY', co, (1 / .0176,) * 3)))[:3]
    tint = noise(n, co, 30., 2.)
    base = n.mixc(n.math('ADD', n.math('MULTIPLY', fib, .55), n.math('MULTIPLY', tint, .5)), (.0030, .0032, .0035), (.0125, .0130, .0145))
    weave = bump(n, hgt, .00030, .8)
    ax, ay = n.t.nodes.new('ShaderNodeTangent'), n.t.nodes.new('ShaderNodeTangent')
    tang = n.t.nodes.new('ShaderNodeMix'); tang.data_type = 'VECTOR'
    n.link(warp, tang.inputs[0]); tang.inputs[4].default_value = (1, 0, 0); tang.inputs[5].default_value = (0, 1, 0)
    n.t.nodes.remove(ax); n.t.nodes.remove(ay)
    cn = bump(n, noise(n, co, 120., 1.), .00012, .5)
    cn = bump(n, beads(n, co), .0013, .5, cn)
    # the fibres sit inside resin, so they have no air interface of their own: a plain anisotropic glint, no grazing sheen
    M['carbon'] = n.surf(n.node('AddShader',
        i0=n.node('BsdfPrincipled', Base_Color=base, Roughness=.6, Metallic=0., Specular_IOR_Level=0., Coat_Weight=1., Coat_Roughness=.045, Coat_IOR=1.52, Coat_Normal=cn),
        i1=n.node('BsdfAnisotropic', Color=n.vmath('SCALE', base, scale=1.5), Roughness=.34, Anisotropy=.80, Tangent=tang.outputs[1], Normal=weave)))

    def pane(name, tint, ior=1.52, bead=.5):
        """One face of a sheet of glass; the second face of the mesh supplies the thickness and the double reflection."""
        n = N(name); co = objco(n)
        nrm = bump(n, beads(n, co), .0024, bead)
        fr = n.node('Fresnel', IOR=ior, Normal=nrm)
        g = n.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.004, Normal=nrm)
        sh = n.math('SUBTRACT', 1., shadow_ray(n))
        return n.surf(n.node('MixShader', i0=n.math('MULTIPLY', fr, sh), i1=n.node('BsdfTransparent', Color=tint), i2=g))
    M['glass'] = pane('glass', (.70, .745, .735))
    M['clear'] = pane('clear', (.965, .97, .97), 1.46, .35)
    M['tail_cover'] = pane('tail_cover', (.82, .085, .060), 1.49, .45)

    def wet(name, col, rough, spec=.5, coat=0., bead=.5, **k):
        n = N(name); co = objco(n); nrm = bump(n, beads(n, co), .0024, bead)
        return n.surf(n.node('BsdfPrincipled', Base_Color=col, Roughness=rough, Specular_IOR_Level=spec, Coat_Weight=coat, Coat_Roughness=.05, Normal=nrm, Coat_Normal=nrm, **k))
    M['gloss_black'] = wet('gloss_black', (.0065, .0065, .007), .10)
    M['rubber'] = wet('rubber', (.010, .010, .0105), .42, .4, bead=.25)
    # dark metallic lacquer on the alloys: fine flake, brake dust towards the hub
    n = N('rim'); co = objco(n)
    r = n.vmath('LENGTH', n.vmath('MULTIPLY', co, (1, 0, 1)))
    dust = n.math('MULTIPLY', n.ramp(r, .24, .06, .15, .8), n.ramp(noise(n, co, 22., 5., .6), .3, .75))
    fl = n.node('TexVoronoi', Vector=co, Scale=2600., _out=1)
    M['rim'] = n.surf(n.node('BsdfPrincipled', Base_Color=n.mixc(dust, (.105, .107, .112), (.040, .032, .025)), Metallic=n.math('SUBTRACT', .85, n.math('MULTIPLY', dust, .7)), Roughness=n.math('ADD', n.math('MULTIPLY', dust, .3), .27),
                             Normal=bump(n, fl, .00006, .35), Coat_Weight=1., Coat_Roughness=.07, Coat_IOR=1.5, Coat_Normal=bump(n, beads(n, co), .002, .4)))
    # tyre: moulded lettering and ribs from a polar map, water film over the tread
    n = N('tyre'); co = objco(n); X, Y, Z = xyz(n, co)
    r = n.vmath('LENGTH', n.vmath('MULTIPLY', co, (1, 0, 1)))
    ang = n.math('DIVIDE', n.math('ARCTAN2', Z, n.math('MULTIPLY', X, n.math('SIGN', Y))), 2 * math.pi)
    uv = n.node('CombineXYZ', X=n.math('ADD', ang, .5), Y=n.math('DIVIDE', n.math('SUBTRACT', r, .250), .074), Z=0.)
    h = tex(n, 'tyre', uv)
    tread = n.ramp(r, .3245, .3262)
    # tread blocks: sipes and slanted lateral grooves
    ph = n.math('ADD', n.math('MULTIPLY', ang, 72.), n.math('MULTIPLY', n.math('ABSOLUTE', Y), 34.))
    lat = n.ramp(n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', ph), .5)), .43, .47)
    sip = n.ramp(n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', n.math('MULTIPLY', ph, 3.)), .5)), .46, .49)
    hh = n.math('SUBTRACT', n.math('MULTIPLY', h, n.math('SUBTRACT', 1., tread)), n.math('MULTIPLY', tread, n.math('MAXIMUM', n.math('MULTIPLY', lat, 4.), sip)))
    b = bump(n, noise(n, co, 420., 3.), .00035, .6); b = bump(n, hh, .0011, 1., b)
    M['tyre'] = n.surf(n.node('BsdfPrincipled', Base_Color=n.mixc(n.ramp(noise(n, co, 16., 4.), .4, .75), (.0105, .0105, .011), (.021, .019, .017)), Roughness=.46, Specular_IOR_Level=.45, Normal=b,
                              Coat_Weight=n.ramp(noise(n, co, 38., 3.), .42, .56, .25, .95), Coat_Roughness=.09, Coat_IOR=1.33, Coat_Normal=b))
    M['black'] = principled('black', (.0035, .0035, .0035), .8, spec=.15)
    n = N('under'); co = objco(n); nz = noise(n, co, 14., 5.)
    M['under'] = M['liner'] = n.surf(n.node('BsdfPrincipled', Base_Color=n.mixc(n.ramp(nz, .35, .7), (.006, .006, .006), (.020, .017, .014)), Roughness=n.ramp(nz, .3, .6, .30, .7), Normal=bump(n, nz, .004, .6)))
    M['plastic'] = wet('plastic', (.0125, .0125, .013), .40, .45)
    M['chrome'] = principled('chrome', (.66, .67, .69), .09, 1)
    M['chrome_dark'] = principled('chrome_dark', (.17, .172, .18), .20, 1)
    n = N('lamp_house'); co = objco(n)
    M['lamp_house'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.014, .014, .0155), Roughness=.30, Normal=bump(n, n.node('TexWave', Vector=n.vmath('MULTIPLY', co, (0, 0, 1)), Scale=62.), .0012, .5)))
    M['tail_house'] = principled('tail_house', (.10, .010, .009), .28)
    # projector lens: solid glass; light scattered inside it pools towards the lower edge
    n = N('lens'); _, Y, Z = xyz(n, objco(n)); gl = 0.
    for yc, zc in ((.602, .601), (.728, .620)):
        d = n.math('SUBTRACT', n.math('ABSOLUTE', Y), yc); z = n.math('SUBTRACT', Z, zc); r = n.math('SQRT', n.math('ADD', n.math('MULTIPLY', d, d), n.math('MULTIPLY', z, z)))
        gl = n.math('ADD', gl, n.math('MULTIPLY', n.math('LESS_THAN', r, .034), n.math('ADD', n.math('MULTIPLY', n.ramp(z, .006, -.022), n.ramp(r, .008, .026, .25, 1.)), n.ramp(r, .0225, .0268, 0., .35))))
    gb = n.node('AddShader', i0=n.node('BsdfPrincipled', Base_Color=(.97, .98, 1), Roughness=.0, IOR=1.50, Transmission_Weight=1.), i1=n.node('Emission', Color=(.72, .86, 1), Strength=n.math('MULTIPLY', gl, 1.9)))
    M['lens'] = n.surf(n.node('MixShader', i0=shadow_ray(n), i1=gb, i2=n.node('BsdfTransparent'))); M['lens'].cycles.emission_sampling = 'NONE'
    n = N('amber'); M['amber'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.55, .15, .012), Roughness=.12, Coat_Weight=1.))
    # light guides are slightly uneven, as moulded acrylic is
    def guide(name, col, s, dim=.55, prism=False):
        n = N(name); co = objco(n); v = n.ramp(noise(n, co, 60., 2.), .3, .7, dim, 1.)
        if prism:                                   # extraction prisms moulded into the back of the ring
            _, Y, Z = xyz(n, co); w = 0.
            for yc, zc in ((.602, .601), (.728, .620)):
                a = n.math('ARCTAN2', n.math('SUBTRACT', Z, zc), n.math('SUBTRACT', n.math('ABSOLUTE', Y), yc)); d = n.math('LESS_THAN', n.math('ABSOLUTE', n.math('SUBTRACT', n.math('ABSOLUTE', Y), yc)), .064)
                w = n.math('ADD', w, n.math('MULTIPLY', d, n.math('ADD', n.math('MULTIPLY', n.math('SINE', n.math('MULTIPLY', a, 110.)), .22), .78)))
            v = n.math('MULTIPLY', v, w)
        lw = n.t.nodes.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = .5
        edge = n.math('SUBTRACT', 1., n.math('MULTIPLY', lw.outputs['Facing'], .85))
        m = n.surf(n.node('BsdfPrincipled', Base_Color=(.35, .35, .36), Roughness=.18, Emission_Color=col, Emission_Strength=n.math('MULTIPLY', n.math('MULTIPLY', v, edge), s)))
        m.cycles.emission_sampling = 'NONE'; return m
    M['led_white'] = guide('led_white', (.80, .90, 1), 4.2, .80, True)
    M['led_brow'] = guide('led_brow', (.82, .91, 1), 2.6, .75)
    M['led_chip'] = guide('led_chip', (.86, .93, 1), 11., 1.)
    n = N('led_beam'); co = objco(n); _, Y, Z = xyz(n, co); f = 0.
    for yc, zc in ((.602, .601), (.728, .620)):
        d = n.math('ABSOLUTE', n.math('SUBTRACT', n.math('ABSOLUTE', Y), yc)); z = n.math('SUBTRACT', Z, zc); in_ = n.math('LESS_THAN', d, .05)
        f = n.math('ADD', f, n.math('MULTIPLY', in_, n.math('MULTIPLY', n.ramp(d, .021, .004), n.math('MULTIPLY', n.ramp(z, .0035, -.0005), n.ramp(z, -.020, -.002, .15, 1.)))))
    M['led_beam'] = n.surf(n.node('Emission', Color=(.88, .94, 1), Strength=n.math('ADD', n.math('MULTIPLY', f, 15.), .10)))
    M['led_red'] = guide('led_red', (1, .030, .012), 3.4, .7)
    n = N('red_refl'); M['red_refl'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.30, .008, .006), Roughness=.15, Coat_Weight=1.))
    M['mirror_glass'] = principled('mirror_glass', (.72, .73, .74), .008, 1)
    n = N('leather'); co = objco(n)
    M['leather'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.020, .017, .015), Roughness=.46, Normal=bump(n, n.node('TexVoronoi', Vector=co, Scale=420.), .0006, .5)))
    M['cloth'] = principled('cloth', (.022, .022, .025), .9)
    M['skin'] = principled('skin', (.23, .125, .080), .5)
    M['idrive'] = principled('idrive', (.01, .01, .012), .15, emit=(.35, .55, 1.), strength=.30)
    M['cluster'] = principled('cluster', (.01, .01, .012), .15, emit=(1., .42, .14), strength=.35)
    M['steel'] = principled('steel', (.35, .35, .36), .28, 1)
    n = N('disc'); co = objco(n); r = n.vmath('LENGTH', n.vmath('MULTIPLY', co, (1, 0, 1)))
    M['disc'] = n.surf(n.node('BsdfPrincipled', Base_Color=(.36, .345, .33), Metallic=1., Roughness=.30, Normal=bump(n, n.node('TexNoise', Vector=n.node('CombineXYZ', X=r, Y=0., Z=0.), Scale=900., Detail=2.), .0003, .5)))
    M['caliper'] = principled('caliper', (.012, .035, .13), .30, coat=1, coat_rough=.08)
    for nm, r in (('roundel', .15), ('plate', .38)):
        n = N(nm); uv = n.t.nodes.new('ShaderNodeTexCoord').outputs['UV']
        M[nm] = n.surf(n.node('BsdfPrincipled', Base_Color=tex(n, nm, uv, False), Roughness=r, Coat_Weight=1. if nm == 'roundel' else .3, Coat_Roughness=.06))
    # standing drops and rivulets: water, transparent to light so the paint underneath stays lit
    n = N('water_drop')
    M['drop'] = n.surf(n.node('MixShader', i0=shadow_ray(n), i1=n.node('BsdfPrincipled', Base_Color=(1, 1, 1), Roughness=0., IOR=1.333, Transmission_Weight=1.), i2=n.node('BsdfTransparent', Color=(.93, .93, .93))))
    return M


# ------------------------------------------------------------------ street
def band(n, v, c, w, soft=.0):
    d = n.math('ABSOLUTE', n.math('SUBTRACT', v, c))
    return n.ramp(d, w + soft, w - soft, smooth=False) if soft else n.math('LESS_THAN', d, w)


ROAD_TILE = 2.0             # metres covered by the scanned tile


def asphalt_material(displaced=True):
    """Scanned wet asphalt under a macro layer: repairs, tar seams, wheel-track polish, rubber, worn paint."""
    n = N('asphalt' if displaced else 'asphalt_far'); P = geom(n); X, Y, _ = xyz(n, P)
    uv = n.vmath('MULTIPLY', P, (1 / ROAD_TILE, 1 / ROAD_TILE, 0))
    dif = tex(n, 'scan/asphalt_pit_lane_Diffuse.jpg', uv, False)
    hgt = tex(n, 'scan/asphalt_pit_lane_Displacement.png', uv)
    old = tex(n, 'scan/road_damaged_clean_Diffuse.jpg', n.vmath('MULTIPLY', P, (1 / 3.1, 1 / 3.1, 0)), False)
    aer = tex(n, 'scan/aerial_asphalt_01_Diffuse.jpg', n.vmath('MULTIPLY', P, (1 / 30., 1 / 30., 0)), False)
    mac = rgb(n, tex(n, 'road_macro', n.vmath('MULTIPLY', n.vmath('ADD', P, (0, 5.55, 0)), (1 / 48., 1 / 11.1, 0))))     # tar seams, repairs, rubber
    tar, patch, rub = mac[:3]
    g = lambda c: n.t.nodes.new('ShaderNodeRGBToBW')
    def bw(c):
        q = g(c); n.link(c, q.inputs[0]); return q.outputs[0]
    lum = n.math('MULTIPLY', bw(dif), n.math('ADD', n.math('MULTIPLY', bw(old), 1.6), .55))
    lum = n.math('MULTIPLY', lum, n.math('ADD', n.math('MULTIPLY', bw(aer), 2.4), .35))
    lum = n.math('MULTIPLY', lum, n.ramp(patch, 0, 1, 1., .52)); lum = n.math('MULTIPLY', lum, n.ramp(rub, 0, 1, 1., .55)); lum = n.math('MULTIPLY', lum, n.ramp(tar, 0, 1, 1., .18))
    asph = n.vmath('SCALE', n.mixc(.30, (1., .985, .96), dif), scale=n.math('MULTIPLY', lum, .21))           # soaked asphalt is roughly half as bright as dry
    # markings: thermoplastic, chipped where the aggregate stands proud
    fine = n.ramp(hgt, .40, .47, smooth=False)
    big = noise(n, P, 1.1, 5., .65)
    keep = n.ramp(n.math('ADD', n.math('MULTIPLY', big, 1.0), n.math('MULTIPLY', fine, .30)), .79, .61)
    wob = n.math('MULTIPLY', n.math('SUBTRACT', noise(n, P, 26., 3.), .5), .014)
    Yw = n.math('ADD', Y, wob); Xw = n.math('ADD', X, wob)
    dash = band(n, n.math('FLOORED_MODULO', Xw, 9.0), 1.8, 1.8, .004)
    yo = n.math('PINGPONG', n.math('ADD', Yw, 20.), 400.) if False else Yw
    lane = 0.
    for y0 in (1.8, -1.8, 13.6, 17.2):
        lane = n.math('MAXIMUM', lane, n.math('MULTIPLY', band(n, yo, y0, .075, .004), dash))
    edge = n.math('MAXIMUM', band(n, yo, -5.10, .070, .004), band(n, yo, 20.5, .070, .004))
    yel = n.math('MAXIMUM', band(n, yo, 5.10, .070, .004), band(n, yo, 10.3, .070, .004))
    white = n.math('MULTIPLY', n.math('MAXIMUM', lane, edge), keep); yel = n.math('MULTIPLY', yel, keep)
    paint = n.math('MAXIMUM', white, yel)
    dirt = n.ramp(noise(n, P, 7., 5., .6), .3, .7, .55, 1.)
    col = n.mixc(paint, asph, n.vmath('SCALE', n.mixc(yel, (.60, .60, .585), (.60, .36, .045)), scale=dirt))
    nb = bump(n, hgt, .075, n.math('SUBTRACT', .55 if displaced else 1., n.math('MULTIPLY', paint, .35)))
    glaze = n.ramp(noise(n, P, 3.2, 4., .6), .35, .65)
    # the water film bridges the texture: its surface is much calmer than the stone below, least so where it has drained away
    film = n.vmath('NORMALIZE', n.vmath('ADD', n.vmath('SCALE', nb, scale=n.math('ADD', n.math('MULTIPLY', glaze, -.20), .42)), (0, 0, .62)))
    m = n.surf(n.node('BsdfPrincipled', Base_Color=col, Roughness=n.math('ADD', n.math('MULTIPLY', tar, -.25), .62), Specular_IOR_Level=.35, Normal=nb,
                      Coat_Weight=n.math('ADD', n.math('MULTIPLY', glaze, .35), .62), Coat_IOR=1.33, Coat_Roughness=n.math('SUBTRACT', n.math('ADD', n.math('MULTIPLY', glaze, -.09), .150), n.math('MULTIPLY', tar, .05)), Coat_Normal=film))
    return m


def ripple_normal(n, P, k):
    f = lambda v: n.math('MULTIPLY', n.math('SUBTRACT', v, .498), 2.)
    X, Y, _ = xyz(n, P)
    a = rgb(n, tex(n, 'ripples/0000', n.vmath('MULTIPLY', P, (1 / bake.RIP_TILE, 1 / bake.RIP_TILE, 0)), label='RIPPLE'))
    c, s = math.cos(.7), math.sin(.7); t = 1 / (bake.RIP_TILE * 1.31)
    U = n.math('MULTIPLY', n.math('ADD', n.math('MULTIPLY', X, c), n.math('MULTIPLY', Y, s)), t); V = n.math('MULTIPLY', n.math('SUBTRACT', n.math('MULTIPLY', Y, c), n.math('MULTIPLY', X, s)), t)
    b = rgb(n, tex(n, 'ripples/0000', n.node('CombineXYZ', X=n.math('ADD', U, .37), Y=n.math('ADD', V, .61), Z=0.), label='RIPPLE2'))
    bx, by = f(b[0]), f(b[1])
    sx = n.math('ADD', f(a[0]), n.math('SUBTRACT', n.math('MULTIPLY', bx, c), n.math('MULTIPLY', by, s)))
    sy = n.math('ADD', f(a[1]), n.math('ADD', n.math('MULTIPLY', bx, s), n.math('MULTIPLY', by, c)))
    # wind chop
    w1, w2 = noise(n, P, 14., 3., .6, (1, .55, 1)), noise(n, n.vmath('ADD', P, (31.7, 12.1, 0)), 14., 3., .6, (1, .55, 1))
    sx = n.math('ADD', n.math('MULTIPLY', sx, k), n.math('MULTIPLY', n.math('SUBTRACT', w1, .5), .045)); sy = n.math('ADD', n.math('MULTIPLY', sy, k), n.math('MULTIPLY', n.math('SUBTRACT', w2, .5), .035))
    return n.vmath('NORMALIZE', n.node('CombineXYZ', X=sx, Y=sy, Z=1.))


def water_material():
    """Surface of the film and the puddles. Refraction offsets are below a millimetre, so transmission goes straight through."""
    n = N('water'); nrm = ripple_normal(n, geom(n), .115)
    fr = n.math('MULTIPLY', n.node('Fresnel', IOR=1.333, Normal=nrm), n.math('SUBTRACT', 1., shadow_ray(n)))
    return n.surf(n.node('MixShader', i0=fr, i1=n.node('BsdfTransparent', Color=(.93, .925, .91)), i2=n.node('BsdfGlossy', Roughness=.018, Normal=nrm)))


def wet_stone(name, base, scale=1., rough=.45, wetness=.85, bricks=None, flood=0.):
    """Concrete, kerbs and paving soaked by rain, puddled in the low spots."""
    n = N(name); P = geom(n)
    nz = noise(n, P, 5. * scale, 6., .62); fine = noise(n, P, 160. * scale, 3.)
    c = n.vmath('SCALE', base, scale=n.ramp(nz, .25, .75, .55, 1.25)); h = n.math('ADD', n.math('MULTIPLY', nz, .6), n.math('MULTIPLY', fine, .25))
    if bricks:
        br = n.t.nodes.new('ShaderNodeTexBrick'); n.link(n.vmath('MULTIPLY', P, (1, 1, 0)), br.inputs['Vector'])
        br.inputs['Scale'].default_value = bricks; br.inputs['Color1'].default_value = (.75, .75, .75, 1); br.inputs['Color2'].default_value = (1.2, 1.15, 1.1, 1); br.inputs['Mortar'].default_value = (.3, .3, .3, 1); br.inputs['Mortar Size'].default_value = .012
        c = n.vmath('MULTIPLY', c, br.outputs[0]); h = n.math('SUBTRACT', h, n.math('MULTIPLY', br.outputs[1], .7))
    pud = n.ramp(noise(n, P, .9, 4., .6), .47 - flood, .60 - flood)
    nb = bump(n, h, .006, .6)
    nw = ripple_normal(n, P, .09)
    fl = n.vmath('NORMALIZE', n.vmath('ADD', n.vmath('SCALE', nb, scale=.35), (0, 0, .65))) if flood else nb
    mx = n.t.nodes.new('ShaderNodeMix'); mx.data_type = 'VECTOR'; n.link(pud, mx.inputs[0]); n.link(fl, mx.inputs[4]); n.link(nw, mx.inputs[5])
    return n.surf(n.node('BsdfPrincipled', Base_Color=c, Roughness=rough, Specular_IOR_Level=.3, Normal=nb, Coat_Weight=wetness, Coat_IOR=1.33, Coat_Roughness=n.ramp(pud, 0, 1, .16 - flood * .5, .02), Coat_Normal=n.vmath('NORMALIZE', mx.outputs[1])))


def emis(name, col, s, sample=False):
    n = N(name)
    m = n.surf(n.node('Emission', Color=col, Strength=s))
    m.cycles.emission_sampling = 'AUTO' if sample else 'NONE'
    return m

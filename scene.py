"""Assembles one shot for Cycles: car, street, water, lights, camera."""
import bpy, os, math, numpy as np
from mathutils import Vector, Matrix
from bl import *
import geo, car, motion as mo, mats, street, wet

LIVE = {}


def disc(name, c, nrm, r, mat, parent=None, up=(0, 0, 1)):
    nrm = geo.unit(np.asarray(nrm, float)); ux = geo.unit(np.cross(up, nrm)); uy = np.cross(nrm, ux)
    na, nr = 72, 8; th = np.arange(na) / na * 2 * np.pi; V, U = [nrm * .004], [[.5, .5]]
    for q in np.linspace(0, 1, nr)[1:]:
        for a in th: V.append(ux * np.cos(a) * r * q + uy * np.sin(a) * r * q + nrm * .004 * (1 - q**2)); U.append([.5 + .5 * q * np.cos(a), .5 + .5 * q * np.sin(a)])
    F = [[0, 1 + i, 1 + (i + 1) % na] for i in range(na)]
    for k in range(nr - 2):
        a, b = 1 + k * na, 1 + (k + 1) * na
        for i in range(na): j = (i + 1) % na; F += [[a + i, b + i, b + j], [a + i, b + j, a + j]]
    o = mesh_obj(name, geo.M(np.array(V) + c + nrm * .002, F, {'n': np.tile(nrm, (len(V), 1))}), mat, uv=np.array(U)); o.parent = parent
    return o


def headlight_projection(l):
    """Low beam of right-hand traffic: hot zone under a sharp cut-off, kerb side kicked up 15 degrees, wide soft foreground."""
    l.use_nodes = True; t = l.node_tree; em = next(q for q in t.nodes if q.type == 'EMISSION')
    class L_(N):
        def __init__(s): s.t = t
    n = L_(); d = mats.xyz(n, n.t.nodes.new('ShaderNodeTexCoord').outputs['Normal']); w = n.math('MAXIMUM', n.math('ABSOLUTE', d[2]), .02)
    u, v = n.math('DIVIDE', d[0], w), n.math('DIVIDE', d[1], w)
    cut = n.math('MULTIPLY', n.math('MAXIMUM', u, 0.), .18)                       # light space: +x is the kerb side
    cut = n.math('MINIMUM', cut, .035)
    vv = n.math('SUBTRACT', v, cut)
    g = lambda a, s: n.math('EXPONENT', n.math('MULTIPLY', n.math('POWER', n.math('DIVIDE', a, s), 2.), -1.))
    hot = n.math('MULTIPLY', g(u, .22), g(n.math('ADD', vv, .030), .040)); wide = n.math('MULTIPLY', g(u, .70), g(n.math('ADD', vv, .10), .17))
    I = n.math('MULTIPLY', n.math('ADD', hot, n.math('MULTIPLY', wide, .16)), n.ramp(vv, .012, -.008, .012, 1.))
    n.link(I, em.inputs['Strength'])


def build_car(M, shot=''):
    sc = bpy.context.scene; root = bpy.data.objects.new('CAR', None); sc.collection.objects.link(root)
    parts = car.cached()
    for k, v in parts.items():
        if k[0] != '_': mesh_obj('car_' + k, v[0], M[v[1]]).parent = root
    for p, nn, r in parts['_emblems']: disc('emblem', p, nn, r, M['roundel'], root)
    for i, (p, nn) in enumerate(parts['_plates']):
        ux = geo.unit(np.cross([0, 0, 1], nn)); uy = np.cross(nn, ux)
        street.quad(f'plate{i}', p + nn * .010, ux * .26, uy * .055, M['plate']).parent = root
        q = geo.box([0, 0, 0], [.004, .268, .062]); R = np.stack([nn, ux, uy], 1)
        mesh_obj(f'plateb{i}', geo.M(q.V @ R.T + p + nn * .004, q.F, {'n': q.A['n'] @ R.T}), M['plastic']).parent = root
    cu = bpy.data.curves.new('badge', 'FONT'); cu.body = '435i'; cu.size = .066; cu.extrude = .0022; cu.bevel_depth = .0006
    cu.font = bpy.data.fonts.load('/usr/local/share/fonts/manar-arabic/rubik.ttf'); cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.space_character = 1.12; cu.materials.append(M['chrome'])
    b = bpy.data.objects.new('badge', cu); sc.collection.objects.link(b); p, nn = parts['_badge']; ux = geo.unit(np.cross([0, 0, 1], nn)); uy = np.cross(nn, ux)
    b.matrix_world = Matrix(np.vstack([np.column_stack([ux, uy, nn, p + nn * .003]), [0, 0, 0, 1]]).tolist()); b.parent = root
    wheels, W, Bk = [], car.wheel(), car.brake()
    for x, yy in ((car.XF, car.YF), (car.XR, car.YR)):
        for sg in (1, -1):
            hub = bpy.data.objects.new('hub', None); sc.collection.objects.link(hub); hub.parent = root; hub.location = (x, sg * yy, car.RT); wheels.append(hub)
            for k, (m, mat) in W.items():
                if k == 'cap': disc('cap', np.array([x, sg * (yy + .0845), car.RT]), (0, sg, 0), .033, M['roundel'], root); continue
                mesh_obj('w_' + k, m if sg > 0 else m.mirror(), M[mat]).parent = hub
            for k, (m, mat) in Bk.items():          # disc and caliper keep their own object space at the hub
                q = geo.M(m.V.copy(), m.F, dict(m.A)); o = mesh_obj('b_' + k, q if sg > 0 else q.mirror(), M[mat]); o.parent = root; o.location = (x, sg * yy, car.RT)
    for s in (1, -1):
        o = street.light(f'HL{s}', 'SPOT', (2.09, s * .665, .605), 260, mo.COOL, root, look=(1, 0, -.012), spot_size=math.radians(140), spot_blend=.6, shadow_soft_size=.030); headlight_projection(o.data)
        o = street.light('TL', 'AREA', (-2.42, s * .62, .82), 9., (1, .035, .015), root, look=(-1, 0, -.25), shape='RECTANGLE', size=.40, size_y=.12); o.visible_camera = False
    o = street.light('PL', 'AREA', (-2.47, 0, .90), .55, (1, .95, .9), root, look=(.45, 0, -1), size=.30); o.visible_glossy = o.visible_camera = False
    street.light('cabin', 'AREA', (.30, .36, .93), .10, (1, .60, .32), root, look=(-1, 0, .25), size=.12).visible_camera = False
    o = street.light('RIG', 'AREA', (-.2, -3.1, 5.4), 125, (.80, .88, 1), root, look=(.0, .46, -1), shape='RECTANGLE', size=6.5, size_y=.8); o.visible_camera = False
    if shot == 'lamp':                     # soft card beside the macro lens: shape on the bumper without touching the lamp itself
        o = street.light('RIG', 'AREA', (3.6, -.2, .30), 16, (.86, .92, 1), root, look=(-1, -.22, .10), shape='RECTANGLE', size=1.5, size_y=.30); o.visible_camera = False
    if shot == 'side':                     # long tube towed level with the car: draws one clean line of light along the flank
        o = street.light('RIG', 'AREA', (0., -8.4, 3.0), 46, (.92, .96, 1), root, look=(0, 1, -.27), shape='RECTANGLE', size=7.5, size_y=.20); o.visible_camera = False
    if shot in ('wheel', 'flank'):         # low bounce board on the camera car, lifts the alloys and the sill
        o = street.light('RIG', 'AREA', (2.5, -4.4, .75), 42, (1, .95, .88), root, look=(-.30, 1, -.08), shape='RECTANGLE', size=1.8, size_y=.45); o.visible_camera = False
    LIVE.update(root=root, wheels=wheels, parts=parts, M=M, scr=parts['_screen'], wip=[])
    return root, wheels, parts


def wiper_phase(t):
    """Intermittent speed: 1.25 s cycle with eased reversals."""
    return .5 - .5 * math.cos(2 * math.pi * ((t + .35) / 1.25 % 1))


def wiped(p):
    """Area of the windscreen the blades keep clear."""
    w = np.clip((.835 - .10 * (p[:, 1] / .62)**2 - p[:, 0]) / .895, 0, 1); q = np.stack([p[:, 1], w], 1); k = np.zeros(len(p), bool)
    for d in car.WIPERS:
        e = q - [d['y'], d['w']]; L = np.linalg.norm(e, axis=1); a = np.rad2deg(np.arctan2(e[:, 1], e[:, 0])); k |= (L > d['L'] * .18) & (L < d['L']) & (a > d['up'] - 3) & (a < d['rest'])
    return k


def set_time(f):
    street.set_time(f)
    for o in LIVE['wip']: me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    LIVE['wip'] = []
    for m, k in zip(car.wipers(LIVE['scr'], wiper_phase(f / mo.FPS)), ('rubber', 'black')):
        o = mesh_obj('wiper', m, LIVE['M'][k]); o.parent = LIVE['root']; LIVE['wip'].append(o)


def animate(root, wheels, cam, frames, shot):
    f0, f1 = frames; last = None
    for f in range(f0 - 1, f1 + 2):
        for e in ((-.5, -.25, 0, .25) if f0 - 1 <= f <= f1 + 1 else (0,)):
            g = f + e; t = g / mo.FPS; x, h, p, r = mo.car_pose(t)
            root.location = (x, 0, h); root.rotation_euler = (r, p, 0); root.keyframe_insert('location', frame=g); root.keyframe_insert('rotation_euler', frame=g)
            for w in wheels: w.rotation_euler = (0, (x - mo.CAR0) / mo.RT, 0); w.keyframe_insert('rotation_euler', index=1, frame=g)
            pos, tgt, roll, foc, fd, fs = mo.camera(t, shot); cam.location = pos; cam.rotation_mode = 'QUATERNION'
            q = (Vector(tgt) - Vector(pos)).to_track_quat('-Z', 'Y') @ Matrix.Rotation(roll, 4, 'Z').to_quaternion()
            if last is not None and q.dot(last) < 0: q.negate()
            last = q.copy(); cam.rotation_quaternion = q; cam.data.lens = foc; cam.data.dof.focus_distance = fd; cam.data.dof.aperture_fstop = fs
            cam.keyframe_insert('location', frame=g); cam.keyframe_insert('rotation_quaternion', frame=g); cam.data.keyframe_insert('lens', frame=g); cam.data.dof.keyframe_insert('focus_distance', frame=g); cam.data.dof.keyframe_insert('aperture_fstop', frame=g)
    for a in bpy.data.actions:
        for lay in a.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves:
                        for k in fc.keyframe_points: k.interpolation = 'LINEAR'


GROUPS = ('lamps', 'prom', 'head', 'tail', 'drl', 'sky', 'city', 'rig', 'misc')


def light_groups(sc):
    vl = sc.view_layers[0]
    for g in GROUPS: vl.lightgroups.add(name=g)
    sc.world.lightgroup = 'sky'
    seen = set()
    for o in list(bpy.data.objects):
        nm = o.name.split('.')[0]
        if o.type == 'LIGHT': g = {'L': 'lamps', 'P': 'prom', 'HL1': 'head', 'HL-1': 'head', 'TL': 'tail', 'PL': 'tail', 'RIG': 'rig'}.get(nm, 'misc')
        elif nm == 'le': g = 'lamps'
        elif nm == 'pg': g = 'prom'
        elif nm.startswith(('bf', 'bs', 'sh', 'sk', 'fairy', 'sign', 'traffic', 'k')): g = 'city'
        elif nm.startswith('car_tl'): g = 'tail'
        elif nm.startswith('car_hl'): g = 'drl'
        else: g = 'misc'
        o.lightgroup = g


def build(shot, frames, res=(1080, 1920), spp=512, threads=0, drops=True, thr=.012):
    import time; T = [time.time()]
    def lap(k): T.append(time.time()); print(f'  {k} {T[-1] - T[-2]:.1f}', flush=True)
    sc = reset(); M = mats.car_materials(); x_near = mo.car_x((frames[0] + frames[1]) / 2 / mo.FPS)
    xs = mo.car_x(np.array(frames) / mo.FPS); street.build_street((xs[0] - 34, xs[1] + 46), x_near)
    lap('street'); root, wheels, parts = build_car(M, shot['n']); lap('car')
    if drops:
        cams = []; px = res[1] / mo.GATE_H * shot['lens']
        for f in np.linspace(frames[0], frames[1], 3 if frames[1] > frames[0] else 1):
            p, tg = mo.camera(f / mo.FPS, shot)[:2]; o = np.array([mo.car_x(f / mo.FPS), 0, 0]); ax = geo.unit((tg - p)[None])[0]; half = math.atan(math.hypot(mo.GATE_H, mo.GATE_W) / 2 / shot['lens']); cams.append((p - o, ax, math.cos(half * 1.12)))
        wet.soak(parts, M['drop'], root, cams, px, wiped)
    lap('drops'); cam = bpy.data.objects.new('CAM', bpy.data.cameras.new('CAM')); sc.collection.objects.link(cam); sc.camera = cam; d = cam.data
    d.sensor_fit = 'VERTICAL'; d.sensor_height = mo.GATE_H; d.sensor_width = mo.GATE_W; d.dof.use_dof = True; d.clip_end = 6000; d.clip_start = .02; d.dof.aperture_blades = 11; d.dof.aperture_ratio = 1.0
    animate(root, wheels, cam, frames, shot)
    lap('keys'); r = sc.render; r.engine = 'CYCLES'; r.fps = mo.FPS; sc.frame_start, sc.frame_end = frames
    r.resolution_x, r.resolution_y = res; r.resolution_percentage = 100; r.use_motion_blur = True; r.motion_blur_shutter = mo.SHUTTER; r.motion_blur_position = 'CENTER'; r.use_persistent_data = False
    for o in sc.objects:
        if o.name.startswith(('hub', 'w_')) or o in wheels: o.cycles.motion_steps = 3 if hasattr(o.cycles, 'motion_steps') else 1
    c = sc.cycles; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = thr; c.adaptive_min_samples = max(12, spp // 8)
    c.max_bounces = 12; c.diffuse_bounces = 3; c.glossy_bounces = 6; c.transmission_bounces = 10; c.transparent_max_bounces = 24; c.volume_bounces = 0
    c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 6.; c.sample_clamp_direct = 0.; c.use_light_tree = True; c.blur_glossy = .35
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'ACCURATE'; c.denoising_quality = 'HIGH'
    vl = sc.view_layers[0]; vl.use_pass_mist = True; vl.use_pass_z = True; ms = sc.world.mist_settings; ms.start = 0.; ms.depth = 250.; ms.falloff = 'LINEAR'
    light_groups(sc)
    if threads: r.threads_mode = 'FIXED'; r.threads = threads
    return sc

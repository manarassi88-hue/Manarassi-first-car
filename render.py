"""render.py OUT FRAMES [--res WxH] [--spp N] [--thr noise] [--nodrops]   32-bit multilayer EXR per frame, grouped by shot; skips frames that exist."""
import os, argparse, time
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('frames'); ap.add_argument('--res', default='1080x1920'); ap.add_argument('--spp', type=int, default=512); ap.add_argument('--thr', type=float, default=.012); ap.add_argument('--threads', type=int, default=0); ap.add_argument('--nodrops', action='store_true'); ap.add_argument('--gpu', action='store_true')
a = ap.parse_args()
import bpy, scene, motion as mo
fr = []
for p in a.frames.split(','):
    if p in mo.TESTS: fr.append(mo.TESTS[p]); continue
    q = [int(v) for v in p.split(':')]; fr += list(range(q[0], (q[1] if len(q) > 1 else q[0]) + 1, q[2] if len(q) > 2 else 1))
os.makedirs(a.out, exist_ok=True); out = lambda f: f'{a.out}/{f:04d}.exr'
fr = [f for f in fr if not os.path.exists(out(f))]
for sh in mo.SHOTS:
    fs = [f for f in fr if mo.shot_of(f) is sh]
    if not fs: continue
    t0 = time.time(); sc = scene.build(sh, (min(fs), max(fs)), tuple(int(v) for v in a.res.split('x')), a.spp, a.threads, not a.nodrops, a.thr)
    if a.gpu:
        pr = bpy.context.preferences.addons['cycles'].preferences
        for ty in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
            try: pr.compute_device_type = ty
            except TypeError: continue
            pr.get_devices(); dv = [d for d in pr.devices if d.type == ty]
            if dv:
                for d in pr.devices: d.use = d.type == ty
                sc.cycles.device = 'GPU'; print('GPU', ty, [d.name for d in dv], flush=True); break
    s = sc.render.image_settings
    if hasattr(s, 'media_type'): s.media_type = 'MULTI_LAYER_IMAGE'
    s.file_format = 'OPEN_EXR_MULTILAYER'; s.color_depth = '32'; s.exr_codec = 'ZIP'
    print(sh['n'], 'built', round(time.time() - t0, 1), flush=True)
    for f in fs:
        t = time.time(); scene.set_time(f); sc.frame_set(f); sc.cycles.seed = f * 7919 % 100003
        sc.render.filepath = out(f) + '.tmp.exr'; bpy.ops.render.render(write_still=True); os.replace(out(f) + '.tmp.exr', out(f)); print('frame', f, round(time.time() - t, 1), flush=True)

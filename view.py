"""view.py out.png a.exr [b.exr ...] : AgX contact sheet, for checks only."""
import sys, os, bpy, numpy as np, PyOpenColorIO as ocio, cv2
CFG = None
def agx(img, look='AgX - Medium High Contrast', ev=0.):
    global CFG
    if CFG is None:
        CFG = ocio.Config.CreateFromFile(os.path.join(bpy.utils.system_resource('DATAFILES'), 'colormanagement', 'config.ocio'))
    t = ocio.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX'); g = ocio.GroupTransform()
    t2 = ocio.LegacyViewingPipeline(); t2.setDisplayViewTransform(t); t2.setLooksOverrideEnabled(True); t2.setLooksOverride(look)
    p = t2.getProcessor(CFG).getDefaultCPUProcessor(); a = np.ascontiguousarray(np.maximum(img[..., :3], 0) * 2.**ev, np.float32).copy(); p.applyRGB(a); return a
def load(f):
    im = bpy.data.images.load(f); 
    return im
def chan(f):
    import OpenEXR
    o = {}
    for p in OpenEXR.File(f, separate_channels=True).parts:
        o.update(p.channels)
    return o
def read(f, chans=('Combined',)):
    x = chan(f); o = {}
    for c in chans:
        k = [q for q in x if ('.' + c + '.') in q or q.startswith(c + '.')]
        s = 'RGB' if c == 'Combined' else 'Z' if c == 'Mist' or c == 'Depth' else 'RGB'
        o[c] = np.squeeze(np.stack([next(x[q].pixels for q in k if q.endswith('.' + e)) for e in s], -1)).astype(np.float32)
    return o
def groups(f, w):
    x = chan(f); o = 0
    for g, k in w.items():
        c = [q for q in x if ('Combined_' + g + '.') in q]
        if not c: continue
        o = o + k * np.stack([next(x[q].pixels for q in c if q.endswith('.' + e)) for e in 'RGB'], -1).astype(np.float32)
    return o
if __name__ == '__main__':
    A = [agx(read(f)['Combined']) for f in sys.argv[2:]]; cv2.imwrite(sys.argv[1], (np.clip(np.hstack(A), 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8))

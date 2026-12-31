import os, sys, bpy, numpy as np, math
from mathutils import Vector
from bl import *
import car, geo
scene = reset()
P = {'paint': principled('paint', (.78,.79,.80), .35, 0, 1, .02), 'carbon': principled('carbon', (.02,.02,.022), .4, 0, 1, .02),
 'black': principled('black', (.004,.004,.004), .9, spec=.1), 'plastic': principled('plastic', (.012,.012,.013), .5), 'gloss_black': principled('gb', (.006,.006,.007), .08),
 'glass': principled('glass', (.006,.007,.008), .02), 'chrome': principled('chrome', (.75,.76,.78), .12, 1), 'chrome_dark': principled('cd', (.3,.3,.32), .2, 1),
 'clear': None, 'lamp_house': principled('lh', (.02,.02,.022), .3), 'tail_cover': None, 'tail_house': principled('th', (.10,.004,.004), .3),
 'led_white': principled('lw', emit=(.8,.9,1), strength=6), 'led_beam': principled('lb', emit=(.8,.9,1), strength=8), 'led_white_dim': principled('lwd', emit=(.8,.9,1), strength=2),
 'led_red': principled('lr', emit=(1,.03,.01), strength=5), 'red_refl': principled('rr', (.4,.01,.01), .1), 'mirror_glass': principled('mg', (.7,.7,.7), .02, 1),
 'leather': principled('lea', (.02,.018,.016), .6), 'tyre': principled('ty', (.012,.012,.012), .55), 'rim': principled('rim', (.008,.008,.009), .15, 0, 1, .02),
 'roundel': principled('rd', (.1,.2,.6), .2), 'steel': principled('st', (.4,.4,.4), .3, 1), 'disc': principled('di', (.45,.44,.43), .3, 1), 'caliper': principled('ca', (.02,.04,.12), .3)}
for k,v in dict(rubber=((.006,.006,.006),.6),lens=((.5,.5,.5),.02),amber=((.4,.12,.01),.2),idrive=((.02,.03,.05),.2),cluster=((.02,.03,.05),.2),skin=((.25,.14,.09),.5),cloth=((.03,.03,.03),.9),under=((.01,.01,.01),.7),liner=((.01,.01,.01),.8)).items(): P[k]=principled(k,v[0],v[1])
P['led_brow']=P['led_chip']=P['led_white']; P['led_white'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value=2.0
P['glass']=principled('g2',(.02,.022,.024),.02)
n = N('clear'); fr = n.node('Fresnel', IOR=1.4)
P['clear'] = n.surf(n.node('MixShader', i0=fr, i1=n.node('BsdfTransparent'), i2=n.node('BsdfGlossy', Roughness=.02)))
n = N('tc'); fr = n.node('Fresnel', IOR=1.4)
P['tail_cover'] = n.surf(n.node('MixShader', i0=fr, i1=n.node('BsdfTransparent', Color=(.75,.05,.04)), i2=n.node('BsdfGlossy', Roughness=.02)))
for k,v in car.cached().items():
    if k[0]!='_': mesh_obj(k, v[0], P[v[1]])
W = car.wheel(); B = car.brake()
for x, yy in ((car.XF, car.YF), (car.XR, car.YR)):
    for sg in (1,-1):
        for d in (W,B):
            for k,(m,mat) in d.items():
                q = geo.M(m.V.copy(), m.F, dict(m.A))
                if sg<0: q = q.mirror()
                q.V = q.V + [x, sg*yy, car.RT]
                mesh_obj('w'+k, q, P[mat])
fl = principled('floor', (.12,.12,.13), .35)
mesh_obj('floor_', geo.box([0,0,-.01],[30,30,.01]), fl)
def area(loc, rot, sx, sy, e):
    l = bpy.data.lights.new('a','AREA'); l.shape='RECTANGLE'; l.size=sx; l.size_y=sy; l.energy=e
    o = bpy.data.objects.new('a', l); o.location=loc; scene.collection.objects.link(o)
    o.rotation_euler = (Vector(rot)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); return o
area((0,0,5),(0,0,0),7,1.2,350); area((0,6,3.2),(0,0,.6),9,.7,260); area((0,-6,3.2),(0,0,.6),9,.7,260); area((8,0,2.5),(0,0,.6),3,.8,120); area((-8,0,2.5),(0,0,.6),3,.8,120)
w = bpy.data.worlds.new('w'); scene.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.10,.11,.13,1)
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); scene.collection.objects.link(cam); scene.camera=cam
scene.render.engine='CYCLES'; c=scene.cycles; c.samples=int(12); c.use_denoising=True; c.max_bounces=6
scene.render.resolution_x, scene.render.resolution_y = 900, 620
scene.view_settings.view_transform='AgX'
V = {'side':((-.13,9,.9),(-.13,0,.72),62),'front34':((6.0,3.6,1.5),(.6,0,.65),62),'rear34':((-6.2,3.6,1.6),(-.5,0,.65),62),'front':((9,0,1.0),(0,0,.7),75),'rear':((-9,0,1.1),(0,0,.75),75),
 'wheel':((2.4,2.6,.7),(1.484,.85,.42),70),'nose':((4.0,1.6,1.0),(1.9,.40,.50),65),'lamp':((3.3,1.75,.80),(1.98,.70,.60),110),'photo':((5.2,1.55,1.05),(1.0,.12,.62),62),'tail':((-4.3,1.7,1.1),(-2.4,.45,.8),70),'high':((4.5,3.0,3.2),(.7,0,.8),55),'mid':((.6,3.4,1.25),(-.2,.8,.95),60)}
for k in (sys.argv[1].split(',') if len(sys.argv)>1 else V):
    loc,tgt,lens = V[k]; cam.location=loc; cam.data.lens=lens
    cam.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=f'{os.path.dirname(os.path.abspath(__file__))}/preview/st_{k}.png'; bpy.ops.render.render(write_still=True)

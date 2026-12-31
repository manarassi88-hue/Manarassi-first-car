"""Thin helpers over bpy: meshes from geo.M, node materials."""
import bpy, numpy as np


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def mesh_obj(name, m, mat=None, coll=None, uv=None):
    me = bpy.data.meshes.new(name)
    V, F = m.V.astype(np.float32), m.F.astype(np.int32)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    if uv is not None:
        l = me.uv_layers.new(name='UV')
        l.uv.foreach_set('vector', uv[F.ravel()].astype(np.float32).ravel())
    n = m.A['n'].astype(np.float32)
    me.normals_split_custom_set_from_vertices(n)
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if mat:
        me.materials.append(mat)
    return ob


class N:
    """Tiny node-graph builder."""
    def __init__(s, name):
        s.mat = bpy.data.materials.new(name)
        s.mat.use_nodes = True
        s.t = s.mat.node_tree
        s.t.nodes.clear()
        s.out = s.t.nodes.new('ShaderNodeOutputMaterial')

    def node(s, kind, _out=0, **inp):
        n = s.t.nodes.new('ShaderNode' + kind)
        for k, v in list(inp.items()):
            if k.startswith('p_'):
                setattr(n, k[2:], v); inp.pop(k)
        for k, v in inp.items():
            key = int(k[1:]) if k[0] == 'i' and k[1:].isdigit() else k.replace('_', ' ')
            s.link(v, n.inputs[key])
        n_out = n.outputs[_out] if isinstance(_out, (int, str)) and len(n.outputs) else n
        return n_out

    def link(s, v, sock):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        else:
            if sock.type == 'RGBA' and len(v) == 3:
                v = (*v, 1)
            sock.default_value = v

    def math(s, op, a, b=0.0, c=0.0, clamp=False):
        n = s.t.nodes.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for v, k in zip((a, b, c), n.inputs):
            s.link(v, k)
        return n.outputs[0]

    def vmath(s, op, a, b=(0, 0, 0), scale=None):
        n = s.t.nodes.new('ShaderNodeVectorMath'); n.operation = op
        s.link(a, n.inputs[0]); s.link(b, n.inputs[1])
        if scale is not None:
            s.link(scale, n.inputs['Scale'])
        return n.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else n.outputs[0]

    def ramp(s, v, a, b, lo=0.0, hi=1.0, smooth=True):
        n = s.t.nodes.new('ShaderNodeMapRange'); n.interpolation_type = 'SMOOTHSTEP' if smooth else 'LINEAR'
        for k, x in zip(('Value', 'From Min', 'From Max', 'To Min', 'To Max'), (v, a, b, lo, hi)):
            s.link(x, n.inputs[k])
        return n.outputs[0]

    def mixc(s, f, a, b):
        n = s.t.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'
        s.link(f, n.inputs[0]); s.link(a, n.inputs[6]); s.link(b, n.inputs[7])
        return n.outputs[2]

    def surf(s, sh):
        s.t.links.new(sh, s.out.inputs[0])
        return s.mat


def principled(name, base=(.8, .8, .8), rough=.5, metal=0., coat=0., coat_rough=.03, emit=None, strength=0., ior=1.5, spec=.5):
    n = N(name)
    kw = dict(Base_Color=base, Roughness=rough, Metallic=metal, Coat_Weight=coat, Coat_Roughness=coat_rough, IOR=ior, Specular_IOR_Level=spec)
    if emit:
        kw.update(Emission_Color=emit, Emission_Strength=strength)
    return n.surf(n.node('BsdfPrincipled', **kw))

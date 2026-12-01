"""Cozy sunset room with a big window — procedural Blender scene (bpy 5.3).

Coordinates (metres): X right, Y toward the window wall, Z up.
The outside view is NOT modelled here: the window opening renders transparent
(film_transparent) and the animated landscape is composited behind it later.
"""
import json
import math
import random
import sys

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

R = random.Random(7)

# ------------------------------------------------------------------ layout
ROOM = dict(x0=-1.75, x1=2.85, y0=-1.6, y1=3.0, h=2.75, wall_t=0.24)
WIN = dict(x0=-0.45, x1=2.45, z0=0.50, z1=2.50)          # window opening in back wall
SUN = dict(elev=3.2, azim=14.0)                           # deg; azim>0 = right of view axis
CAM = dict(loc=(0.30, -0.35, 0.97), target=(0.62, 3.0, 1.175), lens=22.0,
           fstop=2.0, focus=2.3)
BED = dict(x0=-0.85, x1=1.35, y0=-1.5, y1=1.95, top=0.50)


# ------------------------------------------------------------------ helpers
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def new_mat(name, color=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, **kw):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*color, 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    for k, v in kw.items():
        key = {'sheen': 'Sheen Weight', 'sheen_rough': 'Sheen Roughness', 'sss': 'Subsurface Weight',
               'sss_radius': 'Subsurface Radius', 'sss_scale': 'Subsurface Scale',
               'transmission': 'Transmission Weight', 'ior': 'IOR', 'alpha': 'Alpha',
               'coat': 'Coat Weight', 'coat_rough': 'Coat Roughness', 'spec': 'Specular IOR Level',
               'emit': 'Emission Color', 'emit_strength': 'Emission Strength'}[k]
        if isinstance(v, tuple) and len(v) == 3 and key in ('Emission Color',):
            v = (*v, 1)
        p.inputs[key].default_value = v
    return m


def nodes_of(m):
    return m.node_tree.nodes, m.node_tree.links


def add_bump(m, scale=8.0, strength=0.15, detail=6.0, kind='noise', dist=0.01):
    nodes, links = nodes_of(m)
    p = nodes['Principled BSDF']
    tc = nodes.new('ShaderNodeTexCoord')
    if kind == 'noise':
        tex = nodes.new('ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = scale
        tex.inputs['Detail'].default_value = detail
    else:
        tex = nodes.new('ShaderNodeTexVoronoi')
        tex.inputs['Scale'].default_value = scale
    links.new(tc.outputs['Object'], tex.inputs['Vector'])
    b = nodes.new('ShaderNodeBump')
    b.inputs['Strength'].default_value = strength
    b.inputs['Distance'].default_value = dist
    links.new(tex.outputs[0] if kind == 'noise' else tex.outputs['Distance'], b.inputs['Height'])
    links.new(b.outputs['Normal'], p.inputs['Normal'])
    return m


def color_noise(m, c1, c2, scale=3.0, detail=4.0, coord='Object'):
    """Base colour = mix(c1, c2) driven by noise (adds natural variation)."""
    nodes, links = nodes_of(m)
    p = nodes['Principled BSDF']
    tc = nodes.new('ShaderNodeTexCoord')
    n = nodes.new('ShaderNodeTexNoise')
    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = detail
    links.new(tc.outputs[coord], n.inputs['Vector'])
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].position = 0.65
    ramp.color_ramp.elements[1].color = (*c2, 1)
    links.new(n.outputs['Fac'], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], p.inputs['Base Color'])
    return m


def box(name, center, size, mat=None, bevel=0.0, segments=3, coll=None):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = Vector(center)
    link(ob, coll)
    if mat:
        me.materials.append(mat)
    if bevel > 0:
        md = ob.modifiers.new('bevel', 'BEVEL')
        md.width = bevel
        md.segments = segments
        md.limit_method = 'NONE'
    for f in me.polygons:
        f.use_smooth = bevel > 0
    return ob


def cylinder(name, center, radius, depth, mat=None, verts=48, coll=None, smooth=True, cap=True):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=verts,
                          radius1=radius, radius2=radius, depth=depth)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = Vector(center)
    link(ob, coll)
    if mat:
        me.materials.append(mat)
    for f in me.polygons:
        f.use_smooth = smooth
    return ob


def sphere(name, center, radius, mat=None, seg=24, rings=12, coll=None):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=radius)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = Vector(center)
    link(ob, coll)
    if mat:
        me.materials.append(mat)
    for f in me.polygons:
        f.use_smooth = True
    return ob


def freeze(ob):
    """Bake modifiers (incl. cloth at current frame) into plain mesh data."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return ob


def sun_dir():
    e, a = math.radians(SUN['elev']), math.radians(SUN['azim'])
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


# ------------------------------------------------------------------ world / lights / camera
def setup_world(strength=1.0, sun_disc=False):
    sc = bpy.context.scene
    w = bpy.data.worlds.new('World')
    sc.world = w
    nt = w.node_tree
    bg = nt.nodes['Background']
    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = sun_disc
    sky.sun_elevation = math.radians(SUN['elev'])
    # verified with a test render: sun_rotation = +azimuth (to the right of +Y)
    sky.sun_rotation = math.radians(SUN['azim'])
    sky.air_density = 2.0
    sky.aerosol_density = 1.5
    sky.ozone_density = 2.0
    sky.altitude = 40.0
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = strength
    w.lightgroup = 'sun'
    return w, sky


def setup_sun(energy=4.5, color=(1.0, 0.50, 0.24)):
    ld = bpy.data.lights.new('Sun', 'SUN')
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(0.9)
    ob = bpy.data.objects.new('Sun', ld)
    link(ob)
    d = sun_dir()
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    ob.lightgroup = 'sun'
    return ob


def setup_camera():
    sc = bpy.context.scene
    cd = bpy.data.cameras.new('Cam')
    cd.lens = CAM['lens']
    cd.sensor_width = 36.0
    cd.dof.use_dof = True
    cd.dof.focus_distance = CAM['focus']
    cd.dof.aperture_fstop = CAM['fstop']
    ob = bpy.data.objects.new('Cam', cd)
    link(ob)
    ob.location = Vector(CAM['loc'])
    d = Vector(CAM['target']) - Vector(CAM['loc'])
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = ob
    return ob


# ------------------------------------------------------------------ room shell
def build_room():
    r, w = ROOM, WIN
    wall = new_mat('Wall', (0.80, 0.74, 0.66), 0.92)
    add_bump(wall, scale=60, strength=0.08, dist=0.004)
    color_noise(wall, (0.78, 0.72, 0.64), (0.82, 0.76, 0.68), scale=1.5)
    ceil = new_mat('Ceiling', (0.82, 0.78, 0.72), 0.95)
    t = r['wall_t']
    yb = r['y1']                      # inner face of window wall
    H = r['h']
    W = r['x1'] - r['x0']
    # floor
    floor = new_mat('Floor', (0.36, 0.24, 0.15), 0.45, coat=0.2, coat_rough=0.3)
    wood_floor(floor)
    box('Floor', ((r['x0'] + r['x1']) / 2, (r['y0'] + r['y1']) / 2, -0.05), (W + 0.4, r['y1'] - r['y0'] + 0.4, 0.1), floor)
    box('Ceiling', ((r['x0'] + r['x1']) / 2, (r['y0'] + r['y1']) / 2, H + 0.05), (W + 0.4, r['y1'] - r['y0'] + 0.4, 0.1), ceil)
    # side + front walls
    box('WallL', (r['x0'] - 0.05, (r['y0'] + r['y1']) / 2, H / 2), (0.1, r['y1'] - r['y0'] + 0.4, H + 0.2), wall)
    box('WallR', (r['x1'] + 0.05, (r['y0'] + r['y1']) / 2, H / 2), (0.1, r['y1'] - r['y0'] + 0.4, H + 0.2), wall)
    box('WallF', ((r['x0'] + r['x1']) / 2, r['y0'] - 0.05, H / 2), (W + 0.4, 0.1, H + 0.2), wall)
    # window wall split around the opening (thick wall -> deep reveal)
    yc = yb + t / 2
    box('WallB_L', ((r['x0'] + w['x0']) / 2, yc, H / 2), (w['x0'] - r['x0'], t, H), wall)
    box('WallB_R', ((w['x1'] + r['x1']) / 2, yc, H / 2), (r['x1'] - w['x1'], t, H), wall)
    box('WallB_T', ((w['x0'] + w['x1']) / 2, yc, (w['z1'] + H) / 2), (w['x1'] - w['x0'], t, H - w['z1']), wall)
    box('WallB_B', ((w['x0'] + w['x1']) / 2, yc, w['z0'] / 2), (w['x1'] - w['x0'], t, w['z0']), wall)
    # baseboards
    trim = new_mat('Trim', (0.85, 0.82, 0.77), 0.5)
    box('BaseL', (r['x0'] + 0.01, (r['y0'] + r['y1']) / 2, 0.05), (0.02, r['y1'] - r['y0'], 0.1), trim)
    box('BaseB1', ((r['x0'] + w['x0']) / 2, yb - 0.01, 0.05), (w['x0'] - r['x0'], 0.02, 0.1), trim)
    box('BaseB2', ((w['x1'] + r['x1']) / 2, yb - 0.01, 0.05), (r['x1'] - w['x1'], 0.02, 0.1), trim)
    box('BaseR', (r['x1'] - 0.01, (r['y0'] + r['y1']) / 2, 0.05), (0.02, r['y1'] - r['y0'], 0.1), trim)
    box('BaseWB', ((w['x0'] + w['x1']) / 2, yb - 0.01, 0.05), (w['x1'] - w['x0'], 0.02, 0.1), trim)


def wood_floor(m):
    nodes, links = nodes_of(m)
    p = nodes['Principled BSDF']
    tc = nodes.new('ShaderNodeTexCoord')
    mp = nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (1.0, 0.18, 1.0)     # long planks along Y
    links.new(tc.outputs['Object'], mp.inputs['Vector'])
    brick = nodes.new('ShaderNodeTexBrick')
    brick.inputs['Scale'].default_value = 3.2
    brick.inputs['Mortar Size'].default_value = 0.004
    brick.inputs['Color1'].default_value = (0.42, 0.28, 0.17, 1)
    brick.inputs['Color2'].default_value = (0.30, 0.19, 0.11, 1)
    brick.inputs['Mortar'].default_value = (0.12, 0.08, 0.05, 1)
    brick.offset = 0.37
    links.new(mp.outputs['Vector'], brick.inputs['Vector'])
    grain = nodes.new('ShaderNodeTexWave')
    grain.wave_type = 'BANDS'
    grain.bands_direction = 'Y'
    grain.inputs['Scale'].default_value = 9.0
    grain.inputs['Distortion'].default_value = 6.0
    grain.inputs['Detail'].default_value = 4.0
    links.new(tc.outputs['Object'], grain.inputs['Vector'])
    mix = nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 0.35
    links.new(brick.outputs['Color'], mix.inputs['A'])
    links.new(grain.outputs['Color'], mix.inputs['B'])
    links.new(mix.outputs['Result'], p.inputs['Base Color'])
    b = nodes.new('ShaderNodeBump')
    b.inputs['Strength'].default_value = 0.25
    links.new(brick.outputs['Fac'], b.inputs['Height'])
    links.new(b.outputs['Normal'], p.inputs['Normal'])


# ------------------------------------------------------------------ window
def build_window():
    w, r = WIN, ROOM
    yb = r['y1']
    t = r['wall_t']
    frame = new_mat('Frame', (0.035, 0.032, 0.03), 0.35)
    fy = yb + t * 0.62                       # frame plane inside the wall depth
    fd = 0.07                                # frame depth
    fw = 0.055                               # outer frame width
    mw = 0.04                                # mullion width
    x0, x1, z0, z1 = w['x0'], w['x1'], w['z0'], w['z1']
    box('FrameB', ((x0 + x1) / 2, fy, z0 + fw / 2), (x1 - x0, fd, fw), frame, bevel=0.004)
    box('FrameT', ((x0 + x1) / 2, fy, z1 - fw / 2), (x1 - x0, fd, fw), frame, bevel=0.004)
    box('FrameL', (x0 + fw / 2, fy, (z0 + z1) / 2), (fw, fd, z1 - z0), frame, bevel=0.004)
    box('FrameR', (x1 - fw / 2, fy, (z0 + z1) / 2), (fw, fd, z1 - z0), frame, bevel=0.004)
    # three tall panes + transom
    for k in (1, 2):
        xm = x0 + (x1 - x0) * k / 3
        box(f'Mullion{k}', (xm, fy, (z0 + z1) / 2), (mw, fd, z1 - z0), frame, bevel=0.003)
    zt = z1 - 0.42
    box('Transom', ((x0 + x1) / 2, fy, zt), (x1 - x0, fd, mw), frame, bevel=0.003)
    # deep sill (window seat ledge) in light oak
    oak = new_mat('Oak', (0.55, 0.40, 0.26), 0.42, coat=0.15)
    color_noise(oak, (0.50, 0.35, 0.22), (0.60, 0.45, 0.30), scale=12.0)
    box('Sill', ((x0 + x1) / 2, yb + t * 0.3 - 0.04, z0 - 0.02), (x1 - x0 + 0.16, t * 0.6 + 0.12, 0.04), oak, bevel=0.006)
    # curtain rod
    brass = new_mat('Brass', (0.75, 0.55, 0.30), 0.3, metal=1.0)
    rod = cylinder('Rod', ((x0 + x1) / 2 + 0.1, yb - 0.12, z1 + 0.14), 0.011, (x1 - x0) + 0.9, brass)
    rod.rotation_euler = (0, math.pi / 2, 0)
    for xx in (x0 - 0.38, x1 + 0.58):
        sphere('RodEnd', (xx, yb - 0.12, z1 + 0.14), 0.022, brass)


# ------------------------------------------------------------------ bed
def grid(name, sx, sy, nx, ny, loc, mat=None):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=nx, y_segments=ny, size=0.5)
    bmesh.ops.scale(bm, vec=Vector((sx, sy, 1)), verts=bm.verts)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = Vector(loc)
    link(ob)
    if mat:
        me.materials.append(mat)
    for f in me.polygons:
        f.use_smooth = True
    return ob


def cloth_settings(md, mass=0.4, tension=12, shear=6, bend=1.2, quality=7, self_col=True, thick=0.012):
    cs = md.settings
    cs.quality = quality
    cs.mass = mass
    cs.tension_stiffness = tension
    cs.compression_stiffness = tension
    cs.shear_stiffness = shear
    cs.bending_stiffness = bend
    cs.air_damping = 2.0
    cc = md.collision_settings
    cc.distance_min = thick
    cc.use_self_collision = self_col
    cc.self_distance_min = thick * 0.8
    cc.collision_quality = 4


def collider(ob, thick=0.008, friction=8.0):
    md = ob.modifiers.new('Collision', 'COLLISION')
    ob.collision.thickness_outer = thick
    ob.collision.cloth_friction = friction
    return ob


def crumple(ob, amp=0.04, scale=1.6, seed=1):
    rnd = random.Random(seed)
    ph = [rnd.uniform(0, 10) for _ in range(6)]
    for v in ob.data.vertices:
        x, y = v.co.x, v.co.y
        v.co.z += amp * (math.sin(x * scale * 3.1 + ph[0]) * math.cos(y * scale * 2.3 + ph[1])
                         + 0.5 * math.sin(x * scale * 7.3 + y * 5.1 + ph[2])
                         + 0.25 * math.sin(x * scale * 13.0 - y * 11.0 + ph[3]))


def simulate(frames):
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = frames
    for f in range(1, frames + 1):
        sc.frame_set(f)


def fabric_mat(name, color, rough=0.9, sheen=0.7, bump_scale=420.0, bump=0.12):
    m = new_mat(name, color, rough, sheen=sheen, sheen_rough=0.4)
    add_bump(m, scale=bump_scale, strength=bump, detail=2.0, dist=0.002)
    return m


def knit_mat(name, color):
    """Chunky knit: rows of V-shaped stitches built from math nodes in UV space."""
    m = new_mat(name, color, 0.95, sheen=1.0, sheen_rough=0.6)
    nodes, links = nodes_of(m)
    p = nodes['Principled BSDF']
    tc = nodes.new('ShaderNodeTexCoord')
    sep = nodes.new('ShaderNodeSeparateXYZ')
    links.new(tc.outputs['UV'], sep.inputs['Vector'])
    def math_node(op, a=None, b=None, va=None, vb=None):
        n = nodes.new('ShaderNodeMath'); n.operation = op
        if a is not None: links.new(a, n.inputs[0])
        if va is not None: n.inputs[0].default_value = va
        if b is not None: links.new(b, n.inputs[1])
        if vb is not None: n.inputs[1].default_value = vb
        return n
    cols, rows = 40.0, 58.0
    u = math_node('MULTIPLY', sep.outputs['X'], vb=cols)
    v = math_node('MULTIPLY', sep.outputs['Y'], vb=rows)
    fu = math_node('FRACT', u.outputs[0])
    du = math_node('SUBTRACT', fu.outputs[0], vb=0.5)
    adu = math_node('ABSOLUTE', du.outputs[0])
    vv = math_node('ADD', v.outputs[0], adu.outputs[0])          # chevron rows
    fv = math_node('FRACT', vv.outputs[0])
    s1 = math_node('SUBTRACT', fv.outputs[0], vb=0.5)
    s2 = math_node('ABSOLUTE', s1.outputs[0])
    s3 = math_node('MULTIPLY', s2.outputs[0], vb=2.0)
    s4 = math_node('SUBTRACT', va=1.0, b=s3.outputs[0])          # 1 at loop centre
    s5 = math_node('MULTIPLY', adu.outputs[0], vb=2.0)
    s6 = math_node('SUBTRACT', va=1.0, b=s5.outputs[0])          # column falloff
    s7 = math_node('MULTIPLY', s4.outputs[0], s6.outputs[0])
    s8 = math_node('POWER', s7.outputs[0], vb=0.6)
    b = nodes.new('ShaderNodeBump')
    b.inputs['Strength'].default_value = 0.6
    b.inputs['Distance'].default_value = 0.012
    links.new(s8.outputs[0], b.inputs['Height'])
    links.new(b.outputs['Normal'], p.inputs['Normal'])
    ramp = nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (color[0] * 0.45, color[1] * 0.45, color[2] * 0.45, 1)
    ramp.color_ramp.elements[1].color = (*color, 1)
    links.new(s8.outputs[0], ramp.inputs['Fac'])
    links.new(ramp.outputs['Color'], p.inputs['Base Color'])
    return m


def build_bed(sim_frames=45):
    B = BED
    cx, cy = (B['x0'] + B['x1']) / 2, (B['y0'] + B['y1']) / 2
    wood = new_mat('BedWood', (0.30, 0.20, 0.13), 0.5)
    box('BedBase', (cx, cy, 0.16), (B['x1'] - B['x0'] + 0.06, B['y1'] - B['y0'] + 0.06, 0.24), wood, bevel=0.01)
    sheet = fabric_mat('Sheet', (0.82, 0.80, 0.76))
    mat = box('Mattress', (cx, cy, (0.28 + B['top']) / 2), (B['x1'] - B['x0'], B['y1'] - B['y0'], B['top'] - 0.28), sheet, bevel=0.07)
    collider(mat)
    # pillows (cloth with pressure would be slow; shaped boxes + cast)
    pil_mat = fabric_mat('Pillow', (0.80, 0.78, 0.74))
    pillows = []
    for i, (px, py, rz) in enumerate(((-0.45, -1.15, 0.05), (0.62, -1.18, -0.06))):
        pb = box(f'Pillow{i}', (px, py, B['top'] + 0.11), (0.68, 0.46, 0.16), pil_mat, bevel=0.07, segments=6)
        pb.rotation_euler = (0, 0, rz)
        sub = pb.modifiers.new('sub', 'SUBSURF'); sub.levels = 2; sub.render_levels = 2
        cast = pb.modifiers.new('cast', 'CAST'); cast.factor = 0.45
        freeze(pb)
        collider(pb)
        pillows.append(pb)
    # duvet: thick cotton, dropped from slightly above with a crumpled start
    duv_mat = fabric_mat('Duvet', (0.86, 0.84, 0.80), sheen=0.8)
    duv = grid('Duvet', 2.75, 2.55, 92, 86, (cx + 0.05, cy + 0.55, B['top'] + 0.38), duv_mat)
    duv.rotation_euler = (0, 0, 0.02)
    crumple(duv, amp=0.06, scale=1.3, seed=3)
    md = duv.modifiers.new('Cloth', 'CLOTH')
    cloth_settings(md, mass=0.5, tension=14, shear=6, bend=2.5, thick=0.014)
    # knit throw, folded loosely over the right/front part
    knit = knit_mat('Knit', (0.62, 0.50, 0.38))
    th = grid('Throw', 1.25, 1.55, 54, 66, (cx + 0.55, cy + 0.15, B['top'] + 0.75), knit)
    th.rotation_euler = (0.25, -0.35, 0.5)
    crumple(th, amp=0.09, scale=2.2, seed=9)
    md2 = th.modifiers.new('Cloth', 'CLOTH')
    cloth_settings(md2, mass=0.7, tension=10, shear=5, bend=1.8, thick=0.018)
    simulate(sim_frames)
    freeze(duv); freeze(th)
    for ob, t in ((duv, 0.035), (th, 0.03)):
        so = ob.modifiers.new('solid', 'SOLIDIFY'); so.thickness = t; so.offset = 1.0
        sub = ob.modifiers.new('sub', 'SUBSURF'); sub.levels = 1; sub.render_levels = 2
    for pb in pillows:
        pb.modifiers.clear()
    return duv, th

# ------------------------------------------------------------------ render setup
def setup_render(res=(640, 360), spp=24, transparent=True, denoise=True):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = spp
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.use_denoising = denoise
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 6
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.blur_glossy = 1.0
    sc.cycles.sample_clamp_indirect = 6.0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = transparent
    sc.view_settings.view_transform = 'AgX'
    try:
        sc.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
    sc.view_settings.exposure = 0.0


def camera_info(path):
    """Export camera intrinsics/extrinsics + projected sun position for the 2D compositor."""
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    cam = sc.camera
    M = cam.matrix_world.copy()
    Rm = M.to_3x3()
    d_cam = Rm.inverted() @ sun_dir()          # camera space: -Z forward, +Y up
    fx = cam.data.lens / cam.data.sensor_width * sc.render.resolution_x
    u = sc.render.resolution_x / 2 + fx * (d_cam.x / -d_cam.z)
    v = sc.render.resolution_y / 2 - fx * (d_cam.y / -d_cam.z)
    info = dict(res=[sc.render.resolution_x, sc.render.resolution_y], lens=cam.data.lens,
                sensor_width=cam.data.sensor_width, fx=fx, matrix_world=[list(r) for r in M],
                sun_dir=list(sun_dir()), sun_px=[u, v], sun=SUN, cam=CAM, win=WIN, room=ROOM)
    json.dump(info, open(path, 'w'), indent=1)
    return info


# ================================================================== v2 builders
import os
import numpy as np

# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: under ROOT (your data folder)
CACHE = f'{ROOT}/cache'
os.makedirs(CACHE, exist_ok=True)


def set_uv_from_xy(ob, sx, sy):
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name='UVMap')
    uv = me.uv_layers.active.data
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv[li].uv = (co.x / sx + 0.5, co.y / sy + 0.5)


def sim_cached(objs, frames, key, colliders_to_remove=()):
    path = f'{CACHE}/{key}.npz'
    if os.path.exists(path):
        d = np.load(path)
        for ob in objs:
            for m in list(ob.modifiers):
                if m.type == 'CLOTH':
                    ob.modifiers.remove(m)
            ob.data.vertices.foreach_set('co', d[ob.name].ravel())
            ob.data.update()
    else:
        simulate(frames)
        out = {}
        for ob in objs:
            freeze(ob)
            co = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get('co', co)
            out[ob.name] = co.reshape(-1, 3)
        np.savez(path, **out)
    for c in colliders_to_remove:
        bpy.data.objects.remove(c, do_unlink=True)


def ellipsoid(name, center, radii, mat=None):
    ob = sphere(name, center, 1.0, mat, seg=24, rings=12)
    ob.scale = radii
    return ob


def add_wrinkles(m, scale=3.5, strength=0.22):
    """Soft crease lines (distorted wave) layered on top of the existing fine fabric bump."""
    nodes, links = nodes_of(m)
    p = nodes['Principled BSDF']
    prev = p.inputs['Normal'].links[0].from_node if p.inputs['Normal'].links else None
    tc = nodes.new('ShaderNodeTexCoord')
    wv = nodes.new('ShaderNodeTexWave')
    wv.wave_type = 'BANDS'
    wv.inputs['Scale'].default_value = scale
    wv.inputs['Distortion'].default_value = 9.0
    wv.inputs['Detail'].default_value = 3.0
    wv.inputs['Detail Scale'].default_value = 1.5
    links.new(tc.outputs['Object'], wv.inputs['Vector'])
    nz = nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 2.0
    links.new(tc.outputs['Object'], nz.inputs['Vector'])
    mul = nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'
    links.new(wv.outputs['Fac'], mul.inputs[0]); links.new(nz.outputs['Fac'], mul.inputs[1])
    b = nodes.new('ShaderNodeBump')
    b.inputs['Strength'].default_value = strength
    b.inputs['Distance'].default_value = 0.03
    links.new(mul.outputs[0], b.inputs['Height'])
    if prev is not None:
        links.new(prev.outputs['Normal'], b.inputs['Normal'])
    links.new(b.outputs['Normal'], p.inputs['Normal'])


def build_bed2():
    B = BED
    cx, cy = (B['x0'] + B['x1']) / 2, (B['y0'] + B['y1']) / 2
    wood = new_mat('BedWood', (0.28, 0.19, 0.12), 0.5)
    box('BedBase', (cx, cy, 0.15), (B['x1'] - B['x0'] + 0.06, B['y1'] - B['y0'] + 0.06, 0.22), wood, bevel=0.01)
    sheet = fabric_mat('Sheet', (0.80, 0.78, 0.74))
    mat = box('Mattress', (cx, cy, (0.27 + B['top']) / 2), (B['x1'] - B['x0'], B['y1'] - B['y0'], B['top'] - 0.27), sheet, bevel=0.07)
    collider(mat)
    # invisible lumps give the duvet big, lived-in folds
    lumps = []
    for i, (lx, ly, rx, ry, rz) in enumerate([(-0.35, 0.55, 0.22, 0.55, 0.09), (0.55, 0.95, 0.28, 0.35, 0.07),
                                              (0.2, 1.55, 0.30, 0.22, 0.06), (-0.55, 1.45, 0.18, 0.3, 0.05),
                                              (0.9, 0.2, 0.25, 0.5, 0.10), (-0.1, -0.2, 0.35, 0.4, 0.08)]):
        e = ellipsoid(f'Lump{i}', (lx, ly, B['top'] + rz * 0.4), (rx, ry, rz))
        collider(e, thick=0.01)
        lumps.append(e)
    duv_mat = fabric_mat('Duvet', (0.87, 0.85, 0.81), sheen=0.9, bump_scale=600.0, bump=0.1)
    add_wrinkles(duv_mat)
    # subtle quilting seams so it reads as a duvet, not a sheet
    nodes, links = nodes_of(duv_mat)
    duv = grid('Duvet', 2.95, 3.05, 104, 108, (cx + 0.02, 0.48, B['top'] + 0.30), duv_mat)
    set_uv_from_xy(duv, 2.95, 3.05)
    crumple(duv, amp=0.07, scale=1.2, seed=3)
    md = duv.modifiers.new('Cloth', 'CLOTH')
    cloth_settings(md, mass=0.45, tension=16, shear=7, bend=3.0, thick=0.016, quality=6)
    knit = knit_mat('Knit', (0.66, 0.53, 0.40))
    th = grid('Throw', 1.3, 1.65, 58, 72, (0.70, 1.20, B['top'] + 0.42), knit)
    set_uv_from_xy(th, 1.3, 1.65)
    th.rotation_euler = (0.12, -0.18, 0.55)
    crumple(th, amp=0.035, scale=1.8, seed=9)
    md2 = th.modifiers.new('Cloth', 'CLOTH')
    cloth_settings(md2, mass=0.8, tension=10, shear=5, bend=1.4, thick=0.02, quality=6)
    sim_cached([duv, th], 55, 'bed_v3', colliders_to_remove=lumps)
    for ob, t in ((duv, 0.045), (th, 0.03)):
        so = ob.modifiers.new('solid', 'SOLIDIFY'); so.thickness = t; so.offset = 1.0
        sub = ob.modifiers.new('sub', 'SUBSURF'); sub.levels = 1; sub.render_levels = 2
    return duv, th


# ---------------------------------------------------------------- plants
def leaf_mesh(name, length=0.1, width=0.06, shape='ovate', nu=8, nv=12, fold=0.25, curl=0.15):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = []
    for j in range(nv + 1):
        t = j / nv
        if shape == 'heart':
            w = width * (math.sin(math.pi * min(1.0, t * 1.05)) ** 0.75) * (1.15 - 0.55 * t)
        elif shape == 'blade':
            w = width * (0.75 + 0.25 * math.sin(math.pi * t)) * (1 - t ** 3)
        elif shape == 'round':
            w = width * math.sqrt(max(0.0, 1 - (2 * t - 1) ** 2))
        else:
            w = width * (math.sin(math.pi * t) ** 0.85)
        row = []
        for i in range(nu + 1):
            u = (i / nu) * 2 - 1
            x = u * w
            y = t * length
            z = fold * abs(u) * w + curl * length * t * t
            row.append(bm.verts.new((x, y, z)))
        vs.append(row)
    for j in range(nv):
        for i in range(nu):
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    return me


def leaf_material(name, color, trans=(0.55, 0.75, 0.2), edge=None):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    p = nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*color, 1)
    p.inputs['Roughness'].default_value = 0.42
    p.inputs['Coat Weight'].default_value = 0.15
    tr = nodes.new('ShaderNodeBsdfTranslucent')
    tr.inputs['Color'].default_value = (*trans, 1)
    mix = nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = 0.32
    out = nodes['Material Output']
    links.new(p.outputs[0], mix.inputs[1])
    links.new(tr.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs['Surface'])
    color_noise(m, tuple(c * 0.8 for c in color), tuple(min(1, c * 1.15) for c in color), scale=20.0)
    return m


def place_leaf(me, mat, loc, direction, up=(0, 0, 1), roll=0.0, scale=1.0, coll=None):
    ob = bpy.data.objects.new('leaf', me)
    if mat and not me.materials:
        me.materials.append(mat)
    d = Vector(direction).normalized()
    q = d.to_track_quat('Y', 'Z')
    ob.rotation_euler = (q @ Euler((0, roll, 0)).to_quaternion()).to_euler()
    ob.location = Vector(loc)
    ob.scale = (scale, scale, scale)
    link(ob, coll)
    return ob


def pot(name, center, r_top, r_bot, h, mat, soil=True):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r_bot, radius2=r_top, depth=h)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); ob.location = Vector(center); link(ob)
    me.materials.append(mat)
    for f in me.polygons:
        f.use_smooth = True
    bv = ob.modifiers.new('bv', 'BEVEL'); bv.width = 0.004; bv.segments = 2
    if soil:
        sm = new_mat('Soil', (0.09, 0.06, 0.04), 0.95)
        add_bump(sm, scale=300, strength=0.4)
        cylinder(name + 'Soil', (center[0], center[1], center[2] + h / 2 - 0.012), r_top * 0.92, 0.01, sm)
    return ob


def ceramic(name, color, rough=0.35):
    m = new_mat(name, color, rough, coat=0.3, coat_rough=0.2)
    add_bump(m, scale=40, strength=0.05)
    return m


def build_ivy(anchor, n_vines=9, seed=4, length=(0.45, 1.2), leaf_size=0.085):
    rnd = random.Random(seed)
    lm = leaf_material('Ivy', (0.09, 0.26, 0.06), (0.45, 0.62, 0.12))
    variants = [leaf_mesh(f'ivyleaf{k}', 1.0, 0.6 + 0.05 * k, 'heart', fold=0.16 + 0.03 * k, curl=0.10 + 0.05 * k)
                for k in range(4)]
    stem_pts = []
    for vi in range(n_vines):
        L = rnd.uniform(*length)
        ang = rnd.uniform(-1.3, 1.3)
        reach = rnd.uniform(0.08, 0.16)            # how far it creeps over the shelf before falling
        x0, y0, z0 = anchor
        pts = []
        npts = int((L + reach) / 0.025)
        sway = rnd.uniform(-0.15, 0.15)
        for k in range(npts):
            s_ = k * 0.025
            if s_ < reach:
                f = s_ / reach
                p = Vector((x0 + math.sin(ang) * s_, y0 - math.cos(ang) * abs(s_) * 0.8 - 0.02,
                            z0 + 0.03 * math.sin(f * math.pi) - 0.02 * f))
            else:
                d = s_ - reach
                p = Vector((x0 + math.sin(ang) * reach + sway * d / L + 0.025 * math.sin(d * 6 + vi),
                            y0 - math.cos(ang) * reach * 0.8 - 0.02 - 0.03 * math.sin(min(1, d * 4) * 1.57)
                            + 0.012 * math.sin(d * 9 + vi * 2),
                            z0 - 0.02 - d))
            pts.append(p)
        stem_pts.append(pts)
        for k in range(1, npts):
            if rnd.random() < 0.28:
                continue
            t = k / npts
            p0 = pts[k]
            side = 1 if k % 2 == 0 else -1
            dirv = Vector((side * rnd.uniform(0.3, 1.0), -rnd.uniform(0.4, 1.0), rnd.uniform(-0.9, 0.35)))
            size = leaf_size * (1.0 - 0.5 * t) * rnd.uniform(0.75, 1.2)
            place_leaf(variants[rnd.randrange(4)], lm, p0, dirv, roll=rnd.uniform(-0.7, 0.7), scale=size)
    cu = bpy.data.curves.new('ivystem', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.0016
    for pts in stem_pts:
        sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
        for i, p in enumerate(pts):
            sp.points[i].co = (p.x, p.y, p.z, 1)
    ob = bpy.data.objects.new('IvyStems', cu); link(ob)
    cu.materials.append(new_mat('Stem', (0.12, 0.22, 0.06), 0.5))


def build_snake_plant(center, seed=11, n=13, h=(0.45, 0.85)):
    rnd = random.Random(seed)
    m = leaf_material('Snake', (0.08, 0.20, 0.07), (0.35, 0.55, 0.12))
    nodes, links = nodes_of(m)
    # horizontal bands + yellow margin via UV-less object coords on each leaf (generated pattern)
    for k in range(n):
        L = rnd.uniform(*h)
        me = leaf_mesh(f'snk{k}', 1.0, 0.075 / L, 'blade', nu=6, nv=16, fold=0.12, curl=-0.03)
        ang = rnd.uniform(0, 2 * math.pi)
        tilt = rnd.uniform(0.05, 0.28)
        dirv = Vector((math.cos(ang) * tilt, math.sin(ang) * tilt, 1.0))
        base = Vector(center) + Vector((math.cos(ang) * 0.03, math.sin(ang) * 0.03, 0))
        place_leaf(me, m, base, dirv, roll=rnd.uniform(0, 3.14), scale=L)


def build_pilea(center, seed=5, n=16, size=0.045):
    rnd = random.Random(seed)
    lm = leaf_material('Pilea', (0.16, 0.38, 0.08), (0.55, 0.75, 0.15))
    me = leaf_mesh('pileaLeaf', 1.0, 0.5, 'round', fold=-0.15, curl=0.0)
    sm = new_mat('PStem', (0.25, 0.35, 0.10), 0.5)
    for k in range(n):
        ang = rnd.uniform(0, 2 * math.pi)
        el = rnd.uniform(0.35, 1.2)
        L = rnd.uniform(0.08, 0.17)
        d = Vector((math.cos(ang) * math.cos(el), math.sin(ang) * math.cos(el), math.sin(el)))
        tip = Vector(center) + d * L
        cu = bpy.data.curves.new('ps', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.0012
        sp = cu.splines.new('POLY'); sp.points.add(1)
        sp.points[0].co = (*center, 1); sp.points[1].co = (*tip, 1)
        ob = bpy.data.objects.new('pstem', cu); link(ob); cu.materials.append(sm)
        place_leaf(me, lm, tip - Vector((0, 0, 0.004)), Vector((d.x, d.y, 0.25)), roll=rnd.uniform(-0.3, 0.3),
                   scale=size * rnd.uniform(0.7, 1.2))


# ---------------------------------------------------------------- small props
def book(name, center, size, color, rot=(0, 0, 0)):
    cover = new_mat(name + 'C', color, 0.65)
    color_noise(cover, tuple(c * 0.85 for c in color), tuple(min(1, c * 1.1) for c in color), scale=30)
    add_bump(cover, scale=200, strength=0.08)
    ob = box(name, center, size, cover, bevel=0.0025, segments=2)
    ob.rotation_euler = rot
    # page block (slightly inset, cream)
    pages = bpy.data.materials.get('Pages') or new_mat('Pages', (0.86, 0.82, 0.72), 0.8)
    sx, sy, sz = size
    pb = box(name + 'P', center, (sx * 0.96, sy * 0.92, sz * 0.97), pages)
    pb.rotation_euler = rot
    pb.parent = None
    return ob


BOOK_COLORS = [(0.55, 0.20, 0.14), (0.18, 0.25, 0.32), (0.62, 0.52, 0.36), (0.30, 0.35, 0.22),
               (0.72, 0.62, 0.45), (0.42, 0.12, 0.12), (0.20, 0.20, 0.22), (0.66, 0.42, 0.18),
               (0.80, 0.76, 0.66), (0.35, 0.28, 0.40), (0.15, 0.30, 0.28), (0.58, 0.30, 0.25)]


def book_row(x0, x1, y, z, seed=1, lean_last=True):
    rnd = random.Random(seed)
    x = x0
    i = 0
    while x < x1 - 0.03:
        w = rnd.uniform(0.018, 0.045)
        h = rnd.uniform(0.17, 0.25)
        d = rnd.uniform(0.12, 0.16)
        if x + w > x1:
            break
        col = BOOK_COLORS[rnd.randrange(len(BOOK_COLORS))]
        book(f'Bk{seed}_{i}', (x + w / 2, y - d / 2, z + h / 2), (w, d, h), col)
        x += w + rnd.uniform(0.0, 0.004)
        i += 1
    return x


def candle(name, center, r=0.035, h=0.10, wax=(0.92, 0.86, 0.74), lit=True, coll_name='candles'):
    wm = bpy.data.materials.get('Wax') or new_mat('Wax', wax, 0.45, sss=0.6, sss_radius=(0.8, 0.5, 0.3), sss_scale=0.02)
    c = cylinder(name, (center[0], center[1], center[2] + h / 2), r, h, wm, verts=40)
    bv = c.modifiers.new('bv', 'BEVEL'); bv.width = 0.004; bv.segments = 3
    top = center[2] + h
    wick = cylinder(name + 'W', (center[0], center[1], top + 0.006), 0.0012, 0.014, new_mat('Wick', (0.02, 0.02, 0.02), 0.9))
    if lit:
        fm = bpy.data.materials.get('Flame')
        if fm is None:
            fm = new_mat('Flame', (1, 0.6, 0.2), 0.5, emit=(1.0, 0.62, 0.22), emit_strength=45.0)
        fl = ellipsoid(name + 'F', (center[0], center[1], top + 0.022), (0.0055, 0.0055, 0.016), fm)
        fl.visible_shadow = False
        fl.lightgroup = coll_name
        ld = bpy.data.lights.new(name + 'L', 'POINT')
        ld.energy = 1.1
        ld.color = (1.0, 0.58, 0.24)
        ld.shadow_soft_size = 0.008
        lo = bpy.data.objects.new(name + 'L', ld)
        lo.location = (center[0], center[1], top + 0.024)
        link(lo)
        lo.lightgroup = coll_name
        FLAMES.append((name, (center[0], center[1], top + 0.022)))
    return c


FLAMES = []
BULBS = []


def jar_candle(name, center, r=0.04, h=0.09):
    glass = bpy.data.materials.get('JarGlass') or new_mat('JarGlass', (0.95, 0.85, 0.7), 0.05, transmission=1.0, ior=1.45)
    j = cylinder(name + 'J', (center[0], center[1], center[2] + h / 2), r, h, glass, verts=40, cap=False)
    so = j.modifiers.new('so', 'SOLIDIFY'); so.thickness = 0.003
    candle(name, center, r * 0.9, h * 0.45)


def mug(name, center, color=(0.85, 0.82, 0.76)):
    m = ceramic(name + 'M', color, 0.3)
    r, h = 0.042, 0.09
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=r * 0.95, radius2=r, depth=h)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); ob.location = (center[0], center[1], center[2] + h / 2); link(ob)
    me.materials.append(m)
    so = ob.modifiers.new('so', 'SOLIDIFY'); so.thickness = 0.005
    for f in me.polygons:
        f.use_smooth = True
    # remove top cap later via thin tea disc covering it
    tea = new_mat('Tea', (0.30, 0.12, 0.03), 0.05, coat=1.0, coat_rough=0.02)
    cylinder(name + 'T', (center[0], center[1], center[2] + h * 0.82), r * 0.9, 0.004, tea)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.007,
                                     location=(center[0] + r + 0.012, center[1], center[2] + h * 0.55),
                                     rotation=(math.pi / 2, 0, 0))
    hd = bpy.context.object
    hd.data.materials.append(m)
    for f in hd.data.polygons:
        f.use_smooth = True
    STEAM.append((center[0], center[1], center[2] + h))
    return ob


STEAM = []


def headphones(center, rot_z=0.0):
    body = new_mat('Phones', (0.85, 0.83, 0.80), 0.35, coat=0.2)
    pad = new_mat('PhonePad', (0.78, 0.76, 0.72), 0.85, sheen=0.5)
    cx, cy, cz = center
    pivot = bpy.data.objects.new('PhonesPivot', None); link(pivot)
    pivot.location = center; pivot.rotation_euler = (0, 0, rot_z)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.095, minor_radius=0.011, location=(0, 0, 0.0),
                                     rotation=(0, 0, 0), major_segments=64, minor_segments=16)
    band = bpy.context.object; band.data.materials.append(body)
    # keep the half arc only
    bm = bmesh.new(); bm.from_mesh(band.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y < -0.002], context='VERTS')
    bm.to_mesh(band.data); bm.free()
    band.rotation_euler = (math.radians(12), 0, 0); band.location = (0, 0, 0.012)
    band.parent = pivot
    for sx in (-1, 1):
        cup = cylinder('Cup', (sx * 0.097, -0.01, 0.03), 0.042, 0.03, body, verts=48)
        cup.rotation_euler = (0, math.pi / 2, 0)
        bv = cup.modifiers.new('bv', 'BEVEL'); bv.width = 0.008; bv.segments = 4
        cup.parent = pivot
        cu = cylinder('Cush', (sx * 0.078, -0.01, 0.03), 0.04, 0.018, pad, verts=48)
        cu.rotation_euler = (0, math.pi / 2, 0)
        bv = cu.modifiers.new('bv', 'BEVEL'); bv.width = 0.008; bv.segments = 4
        cu.parent = pivot
    for f in band.data.polygons:
        f.use_smooth = True


def photo_texture(path, seed, kind):
    """Small procedural 'photos' (sunsets, sea, forest, city at night) for the wall."""
    import numpy as np
    import cv2
    rnd = np.random.default_rng(seed)
    H, W = 120, 120
    Y, X = np.mgrid[0:H, 0:W] / np.array([H - 1, W - 1])[:, None, None]
    Y = Y[..., None]
    X = X[..., None]
    if kind == 'sunset':
        hz = 0.62
        top = np.array([0.25, 0.30, 0.55]); mid = np.array([0.98, 0.58, 0.36]); low = np.array([0.12, 0.08, 0.10])
        t = np.clip(Y / hz, 0, 1)
        img = np.where(Y < hz, top * (1 - t) + mid * t, low)
        d = np.sqrt((X - 0.6) ** 2 + (Y - 0.57) ** 2)
        img = img + np.exp(-d * 16) * np.array([1.0, 0.8, 0.5])
    elif kind == 'sea':
        img = np.where(Y < 0.5, (0.55 + 0.3 * Y) * np.array([0.6, 0.75, 0.95]),
                       (0.55 - 0.25 * Y) * np.array([0.2, 0.45, 0.6]))
    elif kind == 'forest':
        img = np.ones((H, W, 1)) * np.array([0.75, 0.80, 0.82])
        for k in range(14):
            cxp = rnd.uniform(0, 1); hgt = rnd.uniform(0.3, 0.8)
            mask = (Y[..., 0] > 1 - hgt + np.abs(X[..., 0] - cxp) * 3.0)
            img[mask] = img[mask] * 0.3 + np.array([0.08, 0.14, 0.09]) * 0.7
    else:
        img = (0.05 + 0.12 * Y) * np.array([0.4, 0.4, 0.8])
        lights = (rnd.random((H, W)) > 0.985) & (Y[..., 0] > 0.45)
        img = img.copy(); img[lights] = [1.0, 0.8, 0.5]
    img = np.clip(img, 0, 1).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    cv2.imwrite(path, (img[..., ::-1] * 255).astype(np.uint8))


def polaroid(name, center, normal_axis, tex_path, w=0.085, h=0.10, rot=0.0):
    paper = bpy.data.materials.get('PolaroidPaper') or new_mat('PolaroidPaper', (0.88, 0.86, 0.82), 0.7)
    fr = box(name, center, (w, 0.002, h) if normal_axis == 'y' else (0.002, w, h), paper)
    m = bpy.data.materials.new(name + 'Img')
    nodes, links = m.node_tree.nodes, m.node_tree.links
    p = nodes['Principled BSDF']
    p.inputs['Roughness'].default_value = 0.35
    it = nodes.new('ShaderNodeTexImage')
    it.image = bpy.data.images.load(tex_path)
    links.new(it.outputs['Color'], p.inputs['Base Color'])
    iw, ih = w * 0.84, w * 0.84
    off = Vector((0, -0.0015, 0.008)) if normal_axis == 'y' else Vector((0.0015, 0, 0.008))
    me = bpy.data.meshes.new(name + 'I')
    bm = bmesh.new()
    if normal_axis == 'y':
        coords = [(-iw / 2, 0, -ih / 2), (iw / 2, 0, -ih / 2), (iw / 2, 0, ih / 2), (-iw / 2, 0, ih / 2)]
    else:
        coords = [(0, iw / 2, -ih / 2), (0, -iw / 2, -ih / 2), (0, -iw / 2, ih / 2), (0, iw / 2, ih / 2)]
    vs = [bm.verts.new(c) for c in coords]
    f = bm.faces.new(vs)
    uvl = bm.loops.layers.uv.new()
    for loop, uv in zip(f.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop[uvl].uv = uv
    bm.to_mesh(me); bm.free()
    im = bpy.data.objects.new(name + 'I', me); link(im)
    im.location = Vector(center) + off
    me.materials.append(m)
    fr.rotation_euler = (0, rot, 0) if normal_axis == 'y' else (rot, 0, 0)
    im.rotation_euler = fr.rotation_euler


def framed_print(name, center, w, h, kind, seed=0):
    path = f'{CACHE}/{name}.png'
    photo_texture(path, seed, kind)
    fr_m = bpy.data.materials.get('FrameWood') or new_mat('FrameWood', (0.20, 0.13, 0.08), 0.45)
    t = 0.018
    cx, cy, cz = center
    box(name + 'T', (cx, cy, cz + h / 2 - t / 2), (w, 0.02, t), fr_m, bevel=0.002)
    box(name + 'B', (cx, cy, cz - h / 2 + t / 2), (w, 0.02, t), fr_m, bevel=0.002)
    box(name + 'L', (cx - w / 2 + t / 2, cy, cz), (t, 0.02, h), fr_m, bevel=0.002)
    box(name + 'R', (cx + w / 2 - t / 2, cy, cz), (t, 0.02, h), fr_m, bevel=0.002)
    mat_board = bpy.data.materials.get('MatBoard') or new_mat('MatBoard', (0.88, 0.86, 0.82), 0.8)
    box(name + 'M', (cx, cy + 0.004, cz), (w - 2 * t, 0.004, h - 2 * t), mat_board)
    m = bpy.data.materials.new(name + 'Img')
    nodes, links = m.node_tree.nodes, m.node_tree.links
    p = nodes['Principled BSDF']; p.inputs['Roughness'].default_value = 0.5
    it = nodes.new('ShaderNodeTexImage'); it.image = bpy.data.images.load(path)
    links.new(it.outputs['Color'], p.inputs['Base Color'])
    iw, ih = w - 2 * t - 0.06, h - 2 * t - 0.06
    me = bpy.data.meshes.new(name + 'I'); bm = bmesh.new()
    vs = [bm.verts.new(c) for c in [(-iw / 2, 0, -ih / 2), (iw / 2, 0, -ih / 2), (iw / 2, 0, ih / 2), (-iw / 2, 0, ih / 2)]]
    f = bm.faces.new(vs); uvl = bm.loops.layers.uv.new()
    for loop, uv in zip(f.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop[uvl].uv = uv
    bm.to_mesh(me); bm.free()
    im = bpy.data.objects.new(name + 'I', me); link(im); im.location = (cx, cy - 0.0005, cz); me.materials.append(m)


def lamp(center):
    base = ceramic('LampBase', (0.82, 0.78, 0.70), 0.3)
    b = sphere('LampBody', (center[0], center[1], center[2] + 0.09), 0.075, base)
    b.scale = (1, 1, 1.25)
    cylinder('LampNeck', (center[0], center[1], center[2] + 0.2), 0.012, 0.08, new_mat('LBrass', (0.7, 0.5, 0.28), 0.3, metal=1))
    # pleated shade
    shade = bpy.data.materials.new('Shade')
    nodes, links = shade.node_tree.nodes, shade.node_tree.links
    p = nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (0.95, 0.88, 0.75, 1)
    p.inputs['Roughness'].default_value = 0.9
    tr = nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs['Color'].default_value = (1.0, 0.85, 0.6, 1)
    mix = nodes.new('ShaderNodeMixShader'); mix.inputs['Fac'].default_value = 0.55
    links.new(p.outputs[0], mix.inputs[1]); links.new(tr.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes['Material Output'].inputs['Surface'])
    me = bpy.data.meshes.new('Shade')
    bm = bmesh.new()
    seg, rings = 96, 10
    r_b, r_t, hgt = 0.13, 0.075, 0.17
    rows = []
    for j in range(rings + 1):
        t = j / rings
        row = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            rr = (r_b * (1 - t) + r_t * t) * (1 + 0.035 * (1 if i % 2 == 0 else -1))
            row.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), t * hgt)))
        rows.append(row)
    for j in range(rings):
        for i in range(seg):
            bm.faces.new((rows[j][i], rows[j][(i + 1) % seg], rows[j + 1][(i + 1) % seg], rows[j + 1][i]))
    bm.to_mesh(me); bm.free()
    sh = bpy.data.objects.new('Shade', me); link(sh); me.materials.append(shade)
    sh.location = (center[0], center[1], center[2] + 0.2)
    ld = bpy.data.lights.new('LampL', 'POINT'); ld.energy = 6.5; ld.color = (1.0, 0.66, 0.36); ld.shadow_soft_size = 0.02
    lo = bpy.data.objects.new('LampL', ld); lo.location = (center[0], center[1], center[2] + 0.27); link(lo)
    lo.lightgroup = 'lamp'


def fairy_string(points, n_bulbs, name='Fairy', group='fairy'):
    """points: list of Vector along the wire (polyline). Bulbs spaced evenly along it."""
    wire = bpy.data.materials.get('Wire') or new_mat('Wire', (0.35, 0.22, 0.12), 0.4, metal=0.8)
    bulb = bpy.data.materials.get('Bulb')
    if bulb is None:
        bulb = new_mat('Bulb', (1, 0.8, 0.5), 0.3, emit=(1.0, 0.66, 0.32), emit_strength=38.0)
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = 0.0007
    sp = cu.splines.new('POLY'); sp.points.add(len(points) - 1)
    for i, p in enumerate(points):
        sp.points[i].co = (p.x, p.y, p.z, 1)
    ob = bpy.data.objects.new(name, cu); link(ob); cu.materials.append(wire)
    # arc-length sampling
    seglen = [(points[i + 1] - points[i]).length for i in range(len(points) - 1)]
    total = sum(seglen)
    for k in range(n_bulbs):
        s_ = (k + 0.5) / n_bulbs * total
        acc = 0
        for i, L in enumerate(seglen):
            if acc + L >= s_:
                p = points[i].lerp(points[i + 1], (s_ - acc) / L)
                break
            acc += L
        b = sphere(f'{name}B{k}', p, 0.0055, bulb, seg=12, rings=6)
        b.lightgroup = group
        BULBS.append(tuple(p))


def catenary(a, b, sag, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        p = a.lerp(b, t)
        p = p - Vector((0, 0, sag * 4 * t * (1 - t)))
        pts.append(p)
    return pts


def curtain(name, x0, x1, ytop, ztop, zbot, folds=9, depth=0.05, seed=2):
    rnd = random.Random(seed)
    m = bpy.data.materials.get('Voile')
    if m is None:
        m = bpy.data.materials.new('Voile')
        nodes, links = m.node_tree.nodes, m.node_tree.links
        p = nodes['Principled BSDF']
        p.inputs['Base Color'].default_value = (0.95, 0.93, 0.88, 1)
        p.inputs['Roughness'].default_value = 0.8
        p.inputs['Sheen Weight'].default_value = 0.4
        tr = nodes.new('ShaderNodeBsdfTranslucent'); tr.inputs['Color'].default_value = (1.0, 0.95, 0.88, 1)
        tp = nodes.new('ShaderNodeBsdfTransparent')
        m1 = nodes.new('ShaderNodeMixShader'); m1.inputs['Fac'].default_value = 0.5
        links.new(p.outputs[0], m1.inputs[1]); links.new(tr.outputs[0], m1.inputs[2])
        m2 = nodes.new('ShaderNodeMixShader'); m2.inputs['Fac'].default_value = 0.42
        links.new(m1.outputs[0], m2.inputs[1]); links.new(tp.outputs[0], m2.inputs[2])
        links.new(m2.outputs[0], nodes['Material Output'].inputs['Surface'])
    nx, nz = 90, 70
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    ph = [rnd.uniform(0, 6.28) for _ in range(4)]
    rows = []
    for j in range(nz + 1):
        t = j / nz                       # 0 top .. 1 bottom
        z = ztop - (ztop - zbot) * t
        row = []
        for i in range(nx + 1):
            u = i / nx
            x = x0 + (x1 - x0) * u
            wav = math.sin(u * folds * 2 * math.pi + ph[0] + 0.6 * t * math.sin(u * 5 + ph[1]))
            amp = depth * (0.8 + 0.4 * math.sin(u * 3 + ph[2])) * (0.75 + 0.5 * t)
            y = ytop + amp * wav + 0.01 * math.sin(u * 37 + t * 8 + ph[3]) * t
            row.append(bm.verts.new((x, y, z)))
        rows.append(row)
    for j in range(nz):
        for i in range(nx):
            bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); link(ob); me.materials.append(m)
    for f in me.polygons:
        f.use_smooth = True
    ob.pass_index = 7
    return ob


def build_nook():
    """Desk, lamp, candles, books, shelf with ivy, photos on the left part of the window wall."""
    yb = ROOM['y1']
    oak = bpy.data.materials.get('Oak')
    walnut = new_mat('Walnut', (0.30, 0.19, 0.11), 0.4, coat=0.2)
    color_noise(walnut, (0.26, 0.16, 0.09), (0.36, 0.23, 0.14), scale=18)
    dx0, dx1, dz = -1.72, -0.58, 0.74
    box('DeskTop', ((dx0 + dx1) / 2, yb - 0.28, dz - 0.018), (dx1 - dx0, 0.55, 0.036), walnut, bevel=0.004)
    for lx in (dx0 + 0.05, dx1 - 0.05):
        for ly in (yb - 0.06, yb - 0.50):
            box('DeskLeg', (lx, ly, (dz - 0.036) / 2), (0.04, 0.04, dz - 0.036), walnut, bevel=0.003)
    lamp((-1.42, yb - 0.24, dz))
    candle('CanA', (-0.78, yb - 0.30, dz), r=0.034, h=0.13)
    candle('CanB', (-0.86, yb - 0.20, dz), r=0.028, h=0.08)
    jar_candle('CanJ', (-1.10, yb - 0.42, dz))
    # flat book stack + mug with pens
    for k, (h, c) in enumerate([(0.03, (0.62, 0.52, 0.36)), (0.025, (0.18, 0.25, 0.32)), (0.035, (0.80, 0.76, 0.66))]):
        z0 = dz + sum(hh for hh, _ in [(0.03, 0), (0.025, 0), (0.035, 0)][:k])
        book(f'DeskBk{k}', (-1.18, yb - 0.18, z0 + h / 2), (0.21, 0.15, h), c, rot=(0, 0, 0.06 * (k - 1)))
    pot('DeskPot', (-0.95, yb - 0.12, dz + 0.045), 0.045, 0.036, 0.09, ceramic('PotW', (0.85, 0.83, 0.78)))
    build_pilea((-0.95, yb - 0.12, dz + 0.09), seed=5, n=14, size=0.04)
    # floating shelf with books + ivy pot
    sz = 1.62
    box('Shelf', ((dx0 + dx1) / 2, yb - 0.11, sz), (dx1 - dx0, 0.22, 0.03), walnut, bevel=0.003)
    xend = book_row(dx0 + 0.04, -1.05, yb - 0.005, sz + 0.015, seed=3)
    pot('IvyPot', (-0.82, yb - 0.11, sz + 0.065), 0.07, 0.055, 0.1, ceramic('PotT', (0.72, 0.42, 0.28), 0.6))
    build_ivy((-0.82, yb - 0.16, sz + 0.11), n_vines=7, seed=4)
    candle('CanS', (-0.98, yb - 0.12, sz + 0.015), r=0.03, h=0.09)
    # photos above the desk
    kinds = ['sunset', 'sea', 'forest', 'city', 'sea', 'sunset', 'forest', 'city', 'forest', 'sunset', 'city', 'sea']
    k = 0
    for row, zc in enumerate((1.10, 1.25, 1.40)):
        for col in range(4):
            xc = dx0 + 0.13 + col * 0.125 + (0.025 if row == 1 else 0)
            path = f'{CACHE}/photo{k}.png'
            photo_texture(path, k, kinds[k])
            polaroid(f'Photo{k}', (xc, yb - 0.003, zc), 'y', path, rot=random.Random(k).uniform(-0.08, 0.08))
            k += 1
    framed_print('PrintA', (-0.86, yb - 0.012, 1.26), 0.24, 0.32, 'sea', seed=40)
    framed_print('PrintB', (-1.20, yb - 0.012, 2.08), 0.42, 0.30, 'sunset', seed=41)


def build_sill():
    yb = ROOM['y1']
    z = WIN['z0']
    pot('SillPot1', (0.05, yb + 0.02, z + 0.06), 0.06, 0.048, 0.12, ceramic('PotS', (0.88, 0.86, 0.82)))
    build_snake_plant((0.05, yb + 0.02, z + 0.11), seed=21, n=9, h=(0.22, 0.42))
    pot('SillPot2', (1.95, yb + 0.03, z + 0.045), 0.05, 0.04, 0.09, ceramic('PotT2', (0.70, 0.40, 0.26), 0.6))
    build_pilea((1.95, yb + 0.03, z + 0.085), seed=8, n=18, size=0.05)
    jar_candle('SillJar', (0.72, yb + 0.01, z))
    for k, (h, c) in enumerate([(0.028, (0.42, 0.12, 0.12)), (0.022, (0.72, 0.62, 0.45))]):
        book(f'SillBk{k}', (1.25, yb + 0.02, z + 0.014 + k * 0.026), (0.20, 0.14, h), c, rot=(0, 0, 0.1 * k - 0.05))
    candle('SillCan', (1.25, yb + 0.02, z + 0.05), r=0.03, h=0.07)


def build_right_corner():
    yb = ROOM['y1']
    pot('FloorPot', (2.62, yb - 0.3, 0.17), 0.15, 0.12, 0.34, ceramic('PotF', (0.86, 0.84, 0.80), 0.5))
    build_snake_plant((2.62, yb - 0.3, 0.32), seed=31, n=14, h=(0.55, 1.0))
    curtain('CurtainR', 2.12, 2.82, yb - 0.12, ROOM['h'] - 0.12, 0.02, folds=8, depth=0.055, seed=2)
    curtain('CurtainL', -0.68, -0.30, yb - 0.12, ROOM['h'] - 0.12, 0.02, folds=4, depth=0.045, seed=5)
    # fairy lights: swags along the rod + vertical strands down the right curtain
    zr = WIN['z1'] + 0.13
    yr = yb - 0.15
    pts = []
    xs = [-0.75, -0.05, 0.75, 1.55, 2.30, 2.80]
    for a, b in zip(xs, xs[1:]):
        seg = catenary(Vector((a, yr, zr)), Vector((b, yr, zr)), 0.16, n=24)
        pts += seg if not pts else seg[1:]
    fairy_string(pts, 64, 'FairyRod')
    # three hanging strands, deliberately different lengths (looks hand-hung, not uniform)
    for k, (xv, L) in enumerate(((2.30, 1.30), (2.48, 1.04), (2.66, 1.17))):
        top = Vector((xv, yr - 0.02, zr - 0.02))
        npts = int(round(L / 0.045)) + 1
        pts = [top + Vector((0.015 * math.sin(i * 0.9 + k), -0.01 * math.cos(i * 0.7), -i * 0.045)) for i in range(npts)]
        fairy_string(pts, int(round(16 * L / 1.30)), f'FairyV{k}')


def build_bed_props():
    # tray with mug, book, headphones on the duvet (positions on the draped surface found by raycast)
    pass


def drop_to_surface(x, y, z_from=1.5, ignore=()):
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, nrm, idx, ob, mat = sc.ray_cast(dg, Vector((x, y, z_from)), Vector((0, 0, -1)))
    return (loc, nrm) if hit else (Vector((x, y, BED['top'])), Vector((0, 0, 1)))


def build_bed_props2():
    tray_m = new_mat('Tray', (0.24, 0.15, 0.09), 0.35, coat=0.35, coat_rough=0.15)
    color_noise(tray_m, (0.20, 0.12, 0.07), (0.30, 0.19, 0.11), scale=14)
    loc, n = drop_to_surface(1.02, 0.98)
    loc_b, _ = drop_to_surface(0.86, 0.90)
    loc_c, _ = drop_to_surface(1.18, 1.06)
    z = max(loc.z, loc_b.z, loc_c.z) + 0.006
    tray = box('Tray', (1.02, 0.98, z + 0.008), (0.38, 0.27, 0.016), tray_m, bevel=0.006, segments=3)
    tray.rotation_euler = (0.03, -0.02, 0.22)
    for sx in (-1, 1):   # raised rim
        rim = box('TrayRim', (0, 0, 0), (0.38, 0.012, 0.03), tray_m, bevel=0.004)
        rim.parent = tray; rim.location = (0, sx * 0.13, 0.015)
    mug('Mug', (0.97, 0.96, z + 0.016))
    loc2, n2 = drop_to_surface(0.05, 0.80)
    bk = book('BedBook', (0.05, 0.80, loc2.z + 0.012), (0.16, 0.23, 0.026), (0.40, 0.13, 0.11))
    bk.rotation_euler = (0.04, -0.03, -0.35)
    for ob in bpy.data.objects:
        if ob.name.startswith('BedBookP'):
            ob.rotation_euler = bk.rotation_euler


def export_points(path):
    """Project flame / bulb / steam positions to pixel coords for the compositor."""
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    cam = sc.camera
    Rm = cam.matrix_world.to_3x3()
    fx = cam.data.lens / cam.data.sensor_width * sc.render.resolution_x

    def proj(p):
        d = Rm.inverted() @ (Vector(p) - cam.location)
        return [sc.render.resolution_x / 2 + fx * d.x / -d.z, sc.render.resolution_y / 2 - fx * d.y / -d.z, -d.z]
    data = dict(flames=[(n, proj(p)) for n, p in FLAMES], bulbs=[proj(p) for p in BULBS],
                steam=[proj(p) for p in STEAM])
    json.dump(data, open(path, 'w'), indent=1)
    return data


# ================================================================== night additions
MOON = dict(elev=11.5, azim=20.0)


def moon_dir():
    e, a = math.radians(MOON['elev']), math.radians(MOON['azim'])
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


def setup_moon(energy=1.0, color=(0.78, 0.85, 1.0)):
    ld = bpy.data.lights.new('Moon', 'SUN')
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(0.6)
    ob = bpy.data.objects.new('Moon', ld)
    link(ob)
    ob.rotation_euler = moon_dir().to_track_quat('Z', 'Y').to_euler()
    return ob

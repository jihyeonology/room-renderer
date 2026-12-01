"""Build the scene once and render all passes needed by the compositor.
usage: python3 render_final.py OUTDIR WIDTH SPP_BEAUTY SPP_LIGHTS"""
import sys, os, time, json, math
# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import scene as S
import bpy

out = sys.argv[1]; W = int(sys.argv[2]); H = W * 9 // 16
spp_b = int(sys.argv[3]); spp_l = int(sys.argv[4])
passes = sys.argv[5].split(',') if len(sys.argv) > 5 else ['beauty', 'candles', 'fairy', 'sky']
os.makedirs(out, exist_ok=True)
S.clear()
S.setup_render(res=(W, H), spp=spp_b, transparent=True)
world, sky = S.setup_world(strength=0.13, sun_disc=False)
sun = S.setup_sun(energy=2.6)
S.setup_camera()
S.build_room(); S.build_window(); S.build_bed2(); S.build_nook(); S.build_sill(); S.build_right_corner(); S.build_bed_props2()
S.camera_info(f'{out}/cam.json'); S.export_points(f'{out}/points.json')
sc = bpy.context.scene
vl = sc.view_layers[0]
vl.use_pass_z = True
vl.use_pass_object_index = True
sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
sc.render.image_settings.color_depth = '32'
sc.render.image_settings.exr_codec = 'ZIP'

def set_emission(prefix_mat, k):
    m = bpy.data.materials.get(prefix_mat)
    if m:
        m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = k

base_flame = bpy.data.materials['Flame'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value
base_bulb = bpy.data.materials['Bulb'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value
lights = {o.name: o for o in bpy.data.objects if o.type == 'LIGHT'}

def configure(mode):
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.13 if mode == 'beauty' else 0.0
    for n, o in lights.items():
        if n == 'Sun':
            o.hide_render = mode not in ('beauty', 'sun')
        elif n == 'LampL':
            o.hide_render = mode != 'beauty'
        else:  # candle point lights
            o.hide_render = mode not in ('beauty', 'candles')
    set_emission('Flame', base_flame if mode in ('beauty', 'candles') else 0.0)
    set_emission('Bulb', base_bulb if mode in ('beauty', 'fairy') else 0.0)
    shade = bpy.data.materials.get('Shade')

def mask_mode():
    white = bpy.data.materials.new('MaskW'); bl = bpy.data.materials.new('MaskB')
    for m, c in ((white, (1, 1, 1, 1)), (bl, (0, 0, 0, 1))):
        nt = m.node_tree; nt.nodes.clear()
        e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Color'].default_value = c
        o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], o.inputs['Surface'])
    for o in bpy.data.objects:
        if o.type in ('MESH', 'CURVE'):
            mat = white if o.name.startswith('Curtain') else bl
            o.data.materials.clear(); o.data.materials.append(mat)
        elif o.type == 'LIGHT':
            o.hide_render = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0
    sc.cycles.samples = 8; sc.cycles.use_denoising = False

for mode in passes:
    if mode in ('sky', 'mask'):
        continue
    configure(mode)
    sc.cycles.samples = spp_b if mode == 'beauty' else spp_l
    sc.cycles.adaptive_threshold = 0.02 if mode == 'beauty' else 0.04
    sc.render.filepath = f'{out}/{mode}.exr'
    t = time.time(); bpy.ops.render.render(write_still=True)
    print(mode, 'render', round(time.time() - t, 1), 's', flush=True)

if 'mask' in passes:
    mask_mode()
    sc.render.filepath = f'{out}/mask.exr'
    t = time.time(); bpy.ops.render.render(write_still=True)
    print('mask render', round(time.time() - t, 1), 's', flush=True)

if 'sky' in passes:
    # sky only: everything hidden, sun disc on, opaque film
    for o in bpy.data.objects:
        if o.type != 'CAMERA':
            o.hide_render = True
    sky.sun_disc = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    sc.render.film_transparent = False
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.camera.data.dof.use_dof = False
    sc.render.filepath = f'{out}/sky.exr'
    t = time.time(); bpy.ops.render.render(write_still=True)
    print('sky render', round(time.time() - t, 1), 's', flush=True)

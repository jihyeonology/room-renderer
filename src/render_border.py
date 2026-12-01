"""Re-render only the right-hand region (new fairy strands) for every light pass, so it can be
merged into the existing full-frame passes. usage: python3 render_border.py OUTDIR"""
import sys, os, time, json, math
# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import scene as S
import bpy

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
W, H = 1920, 1080
X0, Y1 = 1250, 900                      # region: x >= X0, y <= Y1 (image coords, y down)
S.MOON = dict(elev=16.0, azim=24.0)     # direction used by the original moon-light pass
S.clear()
S.setup_render(res=(W, H), spp=192, transparent=True)
world, sky = S.setup_world(strength=0.13, sun_disc=False)
S.setup_sun(energy=2.6)
S.setup_moon(energy=1.0)
S.setup_camera()
S.build_room(); S.build_window(); S.build_bed2(); S.build_nook(); S.build_sill(); S.build_right_corner(); S.build_bed_props2()
S.export_points(f'{out}/points.json')
sc = bpy.context.scene
sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
sc.render.image_settings.color_depth = '32'
sc.render.image_settings.exr_codec = 'ZIP'
sc.render.use_border = True
sc.render.use_crop_to_border = False
sc.render.border_min_x = X0 / W
sc.render.border_max_x = 1.0
sc.render.border_min_y = 1.0 - Y1 / H
sc.render.border_max_y = 1.0
em = {n: bpy.data.materials[n].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'] for n in ('Flame', 'Bulb')}
base = {n: em[n].default_value for n in em}
lights = {o.name: o for o in bpy.data.objects if o.type == 'LIGHT'}
candle_lights = {n for n in lights if n not in ('Sun', 'LampL', 'Moon')}

def setup(mode):
    bg = world.node_tree.nodes['Background'].inputs['Strength']
    sky.sun_disc = False
    sky.sun_elevation = math.radians(S.SUN['elev'])
    vis = {'beauty': {'Sun', 'LampL'} | candle_lights, 'sun': {'Sun'}, 'candles': candle_lights, 'fairy': set(),
           'lamp': {'LampL'}, 'moon': {'Moon'}, 'nightsky': set()}[mode]
    for n, o in lights.items():
        o.hide_render = n not in vis
    bg.default_value = {'beauty': 0.13, 'nightsky': 20.0}.get(mode, 0.0)
    if mode == 'nightsky':
        sky.sun_elevation = math.radians(-6.0)
    em['Flame'].default_value = base['Flame'] if mode in ('beauty', 'candles') else 0.0
    em['Bulb'].default_value = base['Bulb'] if mode in ('beauty', 'fairy') else 0.0
    sc.cycles.samples = 192 if mode == 'beauty' else 40
    sc.cycles.adaptive_threshold = 0.02 if mode == 'beauty' else 0.04

for mode in sys.argv[2].split(',') if len(sys.argv) > 2 else ['beauty', 'sun', 'candles', 'fairy', 'lamp', 'moon', 'nightsky']:
    setup(mode)
    sc.render.filepath = f'{out}/{mode}.exr'
    t = time.time(); bpy.ops.render.render(write_still=True)
    print(mode, 'render', round(time.time() - t, 1), 's', flush=True)

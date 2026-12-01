"""Extra passes for the night loop + the sunset->night transition.
usage: python3 render_night.py OUTDIR WIDTH SPP passes(lamp,moon,nightsky,skykeys)"""
import sys, os, time, json, math
# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import scene as S
import bpy
from mathutils import Vector

out = sys.argv[1]; W = int(sys.argv[2]); H = W * 9 // 16; spp = int(sys.argv[3])
passes = sys.argv[4].split(',')
os.makedirs(out, exist_ok=True)
S.clear()
S.setup_render(res=(W, H), spp=spp, transparent=True)
world, sky = S.setup_world(strength=0.13, sun_disc=False)
sun = S.setup_sun(energy=2.6)
moon = S.setup_moon(energy=1.0)
S.setup_camera()
S.build_room(); S.build_window(); S.build_bed2(); S.build_nook(); S.build_sill(); S.build_right_corner(); S.build_bed_props2()
sc = bpy.context.scene
bpy.context.view_layer.update()
cam = sc.camera
Rm = cam.matrix_world.to_3x3()
fx = cam.data.lens / cam.data.sensor_width * W
d = Rm.inverted() @ S.moon_dir()
json.dump(dict(moon_dir=list(S.moon_dir()), moon_px=[W / 2 + fx * d.x / -d.z, H / 2 - fx * d.y / -d.z], moon=S.MOON),
          open(f'{out}/moon.json', 'w'), indent=1)
sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
sc.render.image_settings.color_depth = '32'
sc.render.image_settings.exr_codec = 'ZIP'
mats = {n: bpy.data.materials[n].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'] for n in ('Flame', 'Bulb')}
lights = {o.name: o for o in bpy.data.objects if o.type == 'LIGHT'}

def only(names, world_strength=0.0, emissive=False):
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = world_strength
    for n, o in lights.items():
        o.hide_render = n not in names
    for k, inp in mats.items():
        inp.default_value = inp.default_value if emissive else 0.0

for mode in passes:
    t = time.time()
    if mode == 'lamp':
        only({'LampL'})
    elif mode == 'moon':
        only({'Moon'})
    elif mode == 'nightsky':
        sky.sun_disc = False
        sky.sun_elevation = math.radians(-6.0)
        only(set(), world_strength=20.0)
    elif mode == 'skykeys':
        continue
    sc.cycles.samples = spp
    sc.cycles.adaptive_threshold = 0.04
    sc.render.filepath = f'{out}/{mode}.exr'
    bpy.ops.render.render(write_still=True)
    print(mode, 'render', round(time.time() - t, 1), 's', flush=True)

if 'skykeys' in passes:
    elevs = [round(3.2 - 0.15 * i, 2) for i in range(26)] + [-1.0, -1.5, -2.0, -2.5, -3.0, -4.0, -5.0, -6.0]
    for o in bpy.data.objects:
        if o.type != 'CAMERA':
            o.hide_render = True
    sky.sun_disc = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    sc.render.film_transparent = False
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.camera.data.dof.use_dof = False
    sc.render.image_settings.media_type = 'IMAGE'
    sc.render.image_settings.file_format = 'OPEN_EXR'
    os.makedirs(f'{out}/skykeys', exist_ok=True)
    t = time.time()
    for e in elevs:
        sky.sun_elevation = math.radians(e)
        sc.render.filepath = f'{out}/skykeys/sky_{e:+.2f}.exr'
        bpy.ops.render.render(write_still=True)
    json.dump(elevs, open(f'{out}/skykeys/elevs.json', 'w'))
    print('skykeys', len(elevs), 'render', round(time.time() - t, 1), 's', flush=True)

# Lofi Room — procedural sunset / night loop video

A cozy bedroom with a big window overlooking a sea and city skyline, rendered as YouTube-size (1920×1080, 30 fps) mood video:

| Sunset loop | Night loop |
|---|---|
| ![sunset](preview_sunset.jpg) | ![night](preview_night.jpg) |

Three clips are produced:
- **sunset loop** (60 s, seamless)
- **sunset → night transition** (120 s, plays once)
- **night loop** (60 s, seamless)

Assembled as `sunset loop × N → transition → night loop × M`, they flow from sunset to night without a visible seam.

## How it works
- `src/scene.py` — procedural room built with Blender `bpy` (Cycles): furniture, bed cloth sim, curtains, fairy lights, candles, lamp.
- `src/render_final.py`, `src/render_night.py` — render light passes once (beauty, sun, candles, fairy, lamp, moon, night sky) as multilayer EXR.
- `src/render_border.py`, `src/merge_border.py` — re-render a sub-region and feather-merge it into the passes.
- `src/fix_glint.py` — removes non-physical specular glints on window-frame edges from the sun pass.
- `src/outside.py` — 2D outside view in linear radiance from camera rays: sky keyframes, perspective cloud plane, loop-safe waves, water reflection, city lights, stars and moon.
- `src/composite.py` — relighting by time of day + post (DOF, god rays, bloom, halation, chromatic aberration, ACES, grain).
- `src/make_tod.py` — renders frames for a mode and encodes with ffmpeg: `python3 src/make_tod.py {sunset|night|transition} OUT_DIR 30 WORKERS 2.2`.
- `src/run_all.sh`, `src/run_fix.sh` — batch scripts.

Requirements: Python 3.13, `bpy` (Blender 5.x wheel), numpy, scipy, opencv-python, OpenEXR, ffmpeg.

Data folders (`final/`, `night/`, `border/`, `cache/`, frames) live in the repository root by default. Set the `LOFI_ROOT` environment variable to use another folder. Look for `# your path` comments in the scripts.

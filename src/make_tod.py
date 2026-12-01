"""Render the night loop or the sunset->night transition.
usage: python3 make_tod.py MODE(night|transition) OUT_DIR FPS N_WORKERS E_NIGHT [--only-encode]"""
import os
import subprocess
import sys
import time
from multiprocessing import Process

# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
# your path: under ROOT (your data folder)
D = f'{ROOT}/final'
# your path: under ROOT (your data folder)
N = f'{ROOT}/night'


def worker(mode, out, fps, wi, nw, En):
    import cv2
    import numpy as np
    import composite as C
    comp = C.TimeOfDay(D, N)
    comp.set_night_exposure(En)
    dur = C.T_TR if mode == 'transition' else C.LOOP
    n = int(round(dur * fps))
    off = {'sunset': 0, 'night': 100000, 'transition': 200000}[mode]
    t0 = time.time()
    done = 0
    for i in range(wi, n, nw):
        path = f'{out}/f{i:05d}.png'
        if os.path.exists(path):
            continue
        img = comp.frame_tod(i / fps, seed=off + i, mode=mode)
        cv2.imwrite(path + '.tmp.png', (img[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        os.replace(path + '.tmp.png', path)
        done += 1
        if done % 50 == 0:
            print(f'worker {wi}: {done} frames, {(time.time() - t0) / done:.2f}s/frame', flush=True)


if __name__ == '__main__':
    mode, out, fps, nw, En = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    os.makedirs(out, exist_ok=True)
    if '--only-encode' not in sys.argv:
        ps = [Process(target=worker, args=(mode, out, fps, i, nw, En)) for i in range(nw)]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
    print('encoding...', flush=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', f'{out}/f%05d.png',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-tune', 'film', '-pix_fmt', 'yuv420p',
                    '-profile:v', 'high', '-movflags', '+faststart', f'{out}/{mode}.mp4'], check=True)
    print('done', flush=True)

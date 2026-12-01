import numpy as np, OpenEXR, Imath
def read(path, layer='ViewLayer.Combined', chans='RGBA'):
    f = OpenEXR.InputFile(path); dw = f.header()['dataWindow']
    W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    names = f.header()['channels'].keys()
    out = []
    for c in chans:
        key = f'{layer}.{c}' if f'{layer}.{c}' in names else c
        out.append(np.frombuffer(f.channel(key, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W))
    return np.stack(out, -1)


def write(path, arr, layer='ViewLayer.Combined'):
    """Write an (H,W,C) float array as a multilayer-style EXR readable by read()."""
    import OpenEXR, Imath
    H, W = arr.shape[:2]
    chans = 'RGBA'[:arr.shape[2]]
    hdr = OpenEXR.Header(W, H)
    hdr['channels'] = {f'{layer}.{c}': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)) for c in chans}
    hdr['compression'] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    f = OpenEXR.OutputFile(path, hdr)
    f.writePixels({f'{layer}.{c}': np.ascontiguousarray(arr[..., i]).astype(np.float32).tobytes() for i, c in enumerate(chans)})
    f.close()

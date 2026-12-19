"""one gain per colour channel in linear light, the same for every texel: IN.jpg OUT.jpg "L,a,b" "L,a,b" (from, to)"""
import sys
import numpy as np
from PIL import Image

M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WH = np.array([0.95047, 1.0, 1.08883])


def lab2lin(lab):
    fy = (lab[0] + 16) / 116
    f = np.array([fy + lab[1] / 500, fy, fy - lab[2] / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * WH
    return np.linalg.solve(M, xyz)


a, b = [np.array([float(v) for v in s.split(",")]) for s in sys.argv[3:5]]
g = lab2lin(b) / lab2lin(a)
im = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(np.float64) / 255
lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
if len(sys.argv) > 5 and sys.argv[5] == "white":  # only the white: the gain raised to a weight, 0 at lightness 30, 1 at 65
    Y = lin @ M[1]
    L = 116 * np.where(Y > (6 / 29) ** 3, np.cbrt(Y), Y / (3 * (6 / 29) ** 2) + 4 / 29) - 16
    w = np.clip((L - 30) / 35, 0, 1)
    w = w * w * (3 - 2 * w)
    lin = lin * g[None, None, :] ** w[:, :, None]
else:
    lin = lin * g
over = (lin > 1).any(axis=2).mean()
lin = np.clip(lin, 0, 1)
out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(sys.argv[2], quality=95)
print("gain", np.round(g, 4), "share clipped %.4f" % over)

"""Which frames of a stretch of a clip are sharpest (PROTOCOL_CAT.md, "Creator 7's cat, walking on the page cat's
body", round 2: the face frame is picked by this number, not by eye). CPU only.

usage: python c7_sharp_frames.py VIDEO T0 T1 OUT_DIR [X0,Y0,X1,Y1 as fractions of the frame, default 0.25,0,0.8,0.6]
Sharpness = variance of the Laplacian of the grey picture inside the box, at half size. Prints every frame's time and
number, writes the 6 sharpest (at least 0.2 s apart) as OUT_DIR/sharp_TTTT.jpg (TTTT = centiseconds) and sharp.json.
Frames are read with imageio-ffmpeg's ffmpeg (OpenCV here cannot decode these phone clips).
"""
import json
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

video, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
box = [float(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "0.25,0,0.8,0.6").split(",")]
os.makedirs(out, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()
probe = subprocess.run([FF, "-i", video], capture_output=True, text=True).stderr
line = [ln for ln in probe.splitlines() if "Video:" in ln][0]
W, H = [int(v) for v in [p for p in line.replace(",", " ").split() if "x" in p and p.replace("x", "").isdigit()][0].split("x")]
fps = float([p for p in line.split(",") if " fps" in p][0].split()[0])
cw, ch = int((box[2] - box[0]) * W) // 4 * 2, int((box[3] - box[1]) * H) // 4 * 2  # half size, even
vf = "crop=%d:%d:%d:%d,scale=%d:%d" % (2 * cw, 2 * ch, int(box[0] * W), int(box[1] * H), cw, ch)
raw = subprocess.run([FF, "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", video, "-vf", vf, "-f", "rawvideo",
                      "-pix_fmt", "gray", "-"], capture_output=True).stdout
n = len(raw) // (cw * ch)
g = np.frombuffer(raw[:n * cw * ch], np.uint8).reshape(n, ch, cw)
rows = [(round(t0 + k / fps, 3), float(cv2.Laplacian(g[k], cv2.CV_64F).var())) for k in range(n)]
print("%dx%d at %.2f fps, %d frames from %.2f to %.2f s, box %s" % (W, H, fps, n, t0, t1, box))
for t, s in rows:
    print("%.3f %.1f" % (t, s))
keep = []
for t, s in sorted(rows, key=lambda r: -r[1]):
    if all(abs(t - k[0]) >= 0.2 for k in keep):
        keep.append((t, s))
    if len(keep) == 6:
        break
for t, s in keep:
    subprocess.run([FF, "-v", "error", "-y", "-ss", "%.3f" % t, "-i", video, "-frames:v", "1", "-q:v", "1",
                    os.path.join(out, "sharp_%04d.jpg" % round(100 * t))], check=True)
json.dump({"video": os.path.basename(video), "box": box, "fps": fps, "all": rows, "kept": keep}, open(os.path.join(out, "sharp.json"), "w"), indent=1)
print("kept:", " ".join("%.2f s (%.0f)" % k for k in keep))

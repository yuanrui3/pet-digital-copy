"""The swing as a looping clip, new body over the page cat's: python i3d_legs_clip.py ROOT RUNDIR [ADJUST]"""
import sys, time
D, RUN = sys.argv[1:3]; adj = sys.argv[3:4]; src = open(D + "/tools/i3d_legs.py").read(); cut = lambda a, b: src[src.index(a):src.index(b)]
sys.argv = ["x", D, RUN] + adj; t0 = time.time(); exec(src[:src.index("# ---- the new body")]); z = np.load(D + "/experiments_c7/i3d/vox142.npz"); V, F = z["V"].astype(float), z["F"].astype(int); W = np.load(RUN + "/weights.npz")["W"].astype(float)
NF = 16; ts = (1 - np.cos(np.linspace(0, np.pi, NF))) / 2; TL = [slerp(dL, mir(dR), t) for t in ts]; TR = [slerp(dR, mir(dL), t) for t in ts]
exec(cut("def new_body(i)", "def rot(az, el)")); exec(cut("def rot(az, el)", "PAL = torch")); X, Fp, Wn, f = page_body(); rng = np.random.default_rng(1); S = 480
def draw(Y, Fc, cams, N):
    v = Y[Fc]; nr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); ar = np.linalg.norm(nr, axis=1); cs = np.cumsum(ar); u = (np.arange(N) + rng.random(N)) / N; j = np.searchsorted(cs / cs[-1], u).clip(0, len(Fc) - 1); r = rng.random((N, 2)); s = np.sqrt(r[:, 0]); bc = np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1)
    p = torch.tensor(np.einsum("ij,ijk->ik", bc, v[j]), dtype=torch.float32); n = torch.tensor(nr[j] / (ar[j][:, None] + 1e-20), dtype=torch.float32); g = torch.full((N, 3), 235.); return np.hstack([view(p, n, g, torch.tensor(c, dtype=torch.float32), a, e, S, k) for a, e, c, k in cams])
pc = [float((X[:, 0].min() + X[:, 0].max()) / 2) + .05, float(X[:, 1].min() + .5), 0.]; fr = []
for i in range(NF):
    a = draw(new_body(i)[0], F, ((0, 0, [0, -.03, 0], 1.12), (180, 0, [0, -.03, 0], 1.12), (235, -15, [.35, -.05, -.06], 1.6)), 900_000)[30:450]; b = draw(f(i)[0], Fp, ((0, 0, pc, 1.12), (180, 0, pc, 1.12), (235, -15, [pc[0] + .2, pc[1], 0], 1.6)), 900_000)[30:450]
    cv2.putText(a, "new body", (12, 34), 0, .9, (255, 255, 255), 2, cv2.LINE_AA); cv2.putText(b, "page cat's body, same swing", (12, 34), 0, .9, (255, 255, 255), 2, cv2.LINE_AA); fr.append(np.vstack([a, b])); print(i, "%.0f s" % (time.time() - t0), flush=True)
import imageio.v2 as iio
loop = (fr + fr[-2:0:-1]) * 4; w = iio.get_writer(RUN + "/swing.mp4", fps=14, codec="libx264", quality=8, macro_block_size=4, pixelformat="yuv420p")
for q in loop: w.append_data(q[:, :, ::-1])
w.close(); cv2.imwrite(RUN + "/swing_frames.jpg", np.vstack([np.hstack([fr[i][:, 480 * c:480 * (c + 1)] for i in (0, 5, 8, 10, 15)]) for c in (0,)]), [1, 90]); print("CLIP DONE")

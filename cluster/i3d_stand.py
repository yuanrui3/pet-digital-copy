"""Stage 1b: joints for the whole body, weights from inside the solid, and a plain stand (PROTOCOL_CAT.md, "The new body walks, in plain grey"). CPU.
python i3d_stand.py ROOT OUT [ADJUST.json]   reads OUT/head.npz, writes OUT/stand.npz (the standing body, its joints) and pictures"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from i3d_rig import *
NAMES = ["pelvis", "loin", "chest", "neck1", "neck2", "head", "tail1", "tail2", "tail3", "tail4"] + [a + b for a in ("FL_", "FR_") for b in ("scapula", "humerus", "forearm", "paw", "toe")] + [a + b for a in ("HL_", "HR_") for b in ("femur", "shin", "meta", "toe")]
LEG = dict(FL=10, FR=15, HL=20, HR=24); NB = 28
C = dict(  # joints placed by hand on the slices, in the shape's own frame (x back, y up, z left); front: scapula top, shoulder, elbow, wrist, toe joint, tip; hind: hip, knee, hock, toe joint, tip
    # left out of the public copy (set on a creator's private footage or on a shape made from it). Fill in your own, as [x, y, z] points: FL, FR six each, HL, HR five each, tail five, spine seven;
    # core: the radius of each bone's fixed core; front_x, front_z, hind_back, hind_z: where the paws stand
    FL=None, FR=None, HL=None, HR=None, tail=None, spine=None, core=dict(F=None, H=None), cut=dict(F=[[.1, .85], [.2, .8], [.2, .8], [.1, 1], [.2, 1.1]], H=[[.25, .85], [.2, .85], [.15, .8], [.35, 1.]]),
    front_x=None, front_z=None, hind_back=None, hind_z=None, meta_lean=15., paw_lean=28., tail_up=[12, 32, 45, 50], trunk="smooth")


def bones_of(J):  # segments with the bone that carries each
    out = []
    for n, b in LEG.items(): out += [(b + k, n[0], k, J[n][k], J[n][k + 1]) for k in range(len(J[n]) - 1)]
    return out + [(6 + k, "T", k, J["tail"][k], J["tail"][k + 1]) for k in range(4)]


STEP = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
RAMP = None   # left out of the public copy (set on a creator's private footage or on a shape made from it): five [from, to] places along the body, where pelvis turns into loin, loin into chest, chest into neck, and so on to the head
TRUNK = None   # the same: [front end, rear end, underside of the neck]
MID = None   # the same: rows of the trunk's fixed middle: x, height, half height, half width


def smooth_spine(P, J, conf):  # adjustment 1 of the walk: the whole trunk is one fixed middle, shared out along the spine by wide ramps afterwards
    lab = -np.ones(len(P), int); x, y, zz = P.T; c, h, w = [np.interp(x, MID[:, 0], MID[:, k]) for k in (1, 2, 3)]; lab[(x > TRUNK[0]) & (x < TRUNK[1]) & (((y - c) / h) ** 2 + (zz / w) ** 2 < 1)] = 0; lab[(x < TRUNK[0]) & (y > TRUNK[2])] = 0
    for b, kind, k, a, e in bones_of(J): d = e - a; t = (P - a) @ d / (d @ d); r = np.linalg.norm(P - a - np.clip(t, 0, 1)[:, None] * d, axis=1); c = [.25, .95] if kind == "T" else conf["cut"][kind][k]; lab[(t > c[0]) & (t < c[1]) & (r < (.03 if kind == "T" else conf["core"][kind][k]))] = b
    return lab


def share(W, V):  # the trunk's weight, spread over pelvis, loin, chest, two neck bones and head by place along the body
    x = V[:, 0]; past = [STEP((b - x) / (b - a)) for a, b in RAMP]; q = np.stack([1 - past[0]] + [past[k] - past[k + 1] for k in range(4)] + [past[4]], 1); q = np.clip(q, 0, None); q /= q.sum(1, keepdims=True); t = W[:, :6].sum(1, keepdims=True); W = W.copy(); W[:, :6] = t * q; return W


def weights(V, F, J, conf, say):
    ins, lo, h = solid(V, F); P = (np.argwhere(ins) + .5) * h + lo; lab = smooth_spine(P, J, conf); say("cells", len(P), "fixed per bone", np.bincount(lab[lab >= 0], minlength=NB)); W, it = harmonic(ins, lab, NB); say("weights in", it, "rounds"); W = at_points(ins, lo, h, W, V) ** conf.get("power", 1.); W = W / W.sum(1, keepdims=True); return share(W, V) if conf.get("trunk") == "smooth" else W  # power > 1: a weight starts from nothing without a kink


def two_bone(H, T, a, b, pole):  # the middle joint's place for lengths a, b
    d = T - H; n = min(np.linalg.norm(d), .999 * (a + b)); u = unit(d); c = np.clip((a * a + n * n - b * b) / (2 * a * n), -1, 1); p = pole - (pole @ u) * u; return H + a * (c * u + np.sqrt(1 - c * c) * unit(p))


def legs_to(J, T):  # rest joints and target joints -> a turn and shift per bone, carried down each leg by the smallest turn
    A, b = np.tile(np.eye(3), (NB, 1, 1)), np.zeros((NB, 3))
    for n, i in LEG.items():
        for k in range(len(J[n]) - 1): R = turn(J[n][k + 1] - J[n][k], T[n][k + 1] - T[n][k]); A[i + k], b[i + k] = R, T[n][k] - R @ J[n][k]
    for k in range(4): R = turn(J["tail"][k + 1] - J["tail"][k], T["tail"][k + 1] - T["tail"][k]); A[6 + k], b[6 + k] = R, T["tail"][k] - R @ J["tail"][k]
    return A, b


def stand(J, conf, drop):  # joints of a plain stand, each leg with its own lengths
    T = {}; ln = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1); fx = (J["FL"][1] + J["FR"][1]) / 2; hx = (J["HL"][0] + J["HR"][0]) / 2
    for n, sg in (("FL", 1), ("FR", -1)):
        l = ln(J[n]); top = J[n][0]; sh = np.array([fx[0], 0, sg * (abs(J["FL"][1][2]) + abs(J["FR"][1][2])) / 2]); sh[1] = top[1] - np.sqrt(l[0] ** 2 - (sh[0] - top[0]) ** 2 - (sh[2] - top[2]) ** 2)
        tj = np.array([conf["front_x"] - .04, .035 + drop[n], sg * conf["front_z"]]); a = np.radians(conf["paw_lean"]); wr = tj + l[3] * np.array([np.sin(a), np.cos(a), 0]); el = two_bone(sh, wr, l[1], l[2], np.array([1., 0, sg * .1])); T[n] = np.array([top, sh, el, wr, tj, tj + l[4] * unit(np.array([-1, -.12, 0]))])
    for n, sg in (("HL", 1), ("HR", -1)):
        l = ln(J[n]); hip = J[n][0]; tj = np.array([hx[0] + conf["hind_back"], .038 + drop[n], sg * conf["hind_z"]]); a = np.radians(conf["meta_lean"]); hk = tj + l[2] * np.array([np.sin(a), np.cos(a), 0]); kn = two_bone(hip, hk, l[0], l[1], np.array([-1., 0, sg * .15])); T[n] = np.array([hip, kn, hk, tj, tj + l[3] * unit(np.array([-1, -.15, 0]))])
    q = [J["tail"][0] * [1, 1, .3]]
    for k, l in enumerate(ln(J["tail"])): a = np.radians(conf["tail_up"][k]); q.append(q[-1] + l * np.array([np.cos(a), np.sin(a), 0]))
    T["tail"] = np.array(q); T["spine"] = J["spine"]; return T


def paw_low(Y, W, n): i = LEG[n] + (3 if n[0] == "F" else 2); m = W[:, i:i + 2].sum(1) > .6; return float(np.percentile(Y[m, 1], .5))


if __name__ == "__main__":
    D, OUT = sys.argv[1:3]; t0 = time.time(); say = lambda *a: print(*a, "| %.0f s" % (time.time() - t0), flush=True)
    if len(sys.argv) > 3: C.update(json.load(open(sys.argv[3])))
    z = np.load(OUT + "/head.npz"); V, F = z["V"].astype(float), z["F"].astype(int); J = {k: std(C[k]) for k in ("FL", "FR", "HL", "HR", "tail")}; J["spine"] = np.array(C["spine"], float); W = weights(V, F, J, C, say).astype(float); drop = dict.fromkeys(LEG, 0.)
    for _ in range(3):
        T = stand(J, C, drop); A, b = legs_to(J, T); Y = skin(V, W, A, b); low = {n: paw_low(Y, W, n) for n in LEG}
        for n in LEG: drop[n] -= low[n]
    T = stand(J, C, drop); A, b = legs_to(J, T); Y = skin(V, W, A, b); say("lowest point of each paw", {n: round(paw_low(Y, W, n), 4) for n in LEG})
    for n in LEG: say(n, "segments", np.linalg.norm(np.diff(J[n], axis=0), axis=1).round(3), "stand", T[n].round(3).tolist())
    v = lambda P: np.einsum("ij,ij->", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])) / 6; mid = (np.abs(Y[:, 0]) < .12); top, bot = Y[mid, 1].max(), Y[mid, 1].min(); say("volume kept %.3f" % (v(Y) / v(V)), "trunk depth / back height %.3f" % ((top - bot) / top), "belly clearance / back height %.3f" % (bot / top))
    np.savez_compressed(OUT + "/stand.npz", V=Y.astype(np.float32), F=F.astype(np.int32), W0=W.astype(np.float32), **{"J_" + k: q for k, q in T.items()}, V0=V.astype(np.float32), **{"R_" + k: q for k, q in J.items()}, conf=json.dumps(C)); say("saved")
    dr = Drawer(Y, F).pose(Y); m = [(Y[:, 0].min() + Y[:, 0].max()) / 2, .45, 0]; cv2.imwrite(OUT + "/stand_views.jpg", dr.eight(m, 1.0), [1, 88]); B = [T[n] for n in LEG] + [T["tail"], T["spine"]]
    cv2.imwrite(OUT + "/stand_close.jpg", np.vstack([np.hstack([dr.view(a, e, c, k, 520, bones=B if w else None) for a, e, c, k, w in r]) for r in (((0, 0, [-.05, .45, 0], 1.15, 1), (0, -89, [-.05, .3, 0], 1.15, 0), (90, 0, [0, .45, 0], 1.8, 0), (270, 0, [0, .45, 0], 1.8, 0)), ((0, 0, [.35, .35, 0], 2.2, 0), (180, 0, [.35, .35, 0], 2.2, 0), (0, 0, [-.35, .35, 0], 2.2, 0), (180, 0, [-.35, .35, 0], 2.2, 0)))]), [1, 88]); say("STAND DONE")

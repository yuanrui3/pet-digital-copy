"""Stage 2b: the new body on the page cat's path (PROTOCOL_CAT.md, "The new body walks, in plain grey"). CPU.
python i3d_walk.py ROOT OUT A|B check             the skeleton alone: reach, joint angles, paw paths
python i3d_walk.py ROOT OUT A|B skin              every step's skin at the paws and joints: slide, sinking, stretch
python i3d_walk.py ROOT OUT A|B draw PART PARTS   its share of the clip's frames
  (sheet, join, draw, clip with the word "coat" at the end: the same in the cat's coat, OUT/../coat/coat.npz)
Room: y up, floor at 0, lengths in the shape's units (UNIT metres each). Each paw's lift and landing times are the source walk's; the places are laid anew under this body."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from i3d_rig import *
from i3d_stand import LEG, NB, STEP, two_bone, C as SC
from scipy.interpolate import PchipInterpolator
D, OUT, WHICH, MODE = sys.argv[1:5]; t0 = time.time(); say = lambda *a: print(*a, "| %.0f s" % (time.time() - t0), flush=True)
K = dict(unit=.31, bend=.6, head=.7, pelvis_yaw=4., pelvis_roll=2.5, chest_yaw=3., scapula=.05, sway=.02, lift=.095, height=0., ahead=dict(F=.04, H=0.), most=.95, apart=0., bow=0., pace=.8, path=2., turn=3., around=0.,
         hind=[[0, 36], [.5, 28], [.85, 8], [1, -8]], fore=[[0, 32], [.5, 27], [.85, 8], [1, -10]], hind_swing=[[0, -8], [.3, 5], [.6, 20], [1, 36]], fore_swing=[[0, -10], [.4, -45], [.75, 5], [1, 32]], toe_swing=dict(H=[[0, 0], [.35, 50], [.75, 10], [1, 0]], F=[[0, 0], [.35, 60], [.75, 10], [1, 0]]))
if os.path.exists(OUT + "/walk_adjust.json"): K.update(json.load(open(OUT + "/walk_adjust.json")))
z = np.load(OUT + "/stand.npz"); V, F, W = z["V0"].astype(np.float64), z["F"].astype(int), z["W0"].astype(np.float64); J, T = ({k: z[p + k].astype(float) for k in ("FL", "FR", "HL", "HR", "tail", "spine")} for p in ("R_", "J_"))
s = np.load(OUT + "/walk_src.npz"); g = lambda k: s[WHICH + "_" + k]; U = K["unit"]; hips, shou, down = g("hips") / U, g("shoulders") / U, g("down"); n = len(hips); G1 = lambda x, sg: nd.gaussian_filter1d(np.asarray(x, float), sg, axis=0, mode="nearest"); SRC = dict(FL=1, FR=0, HL=3, HR=2)
yaw_of = lambda v: np.unwrap(np.arctan2(v[:, 2], -v[:, 0]))      # 0: facing -x, as the body is made; + turns the nose to its left (+z)
Ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); hz = lambda v: v * [1, 0, 1]
th = G1(yaw_of(hz(shou - hips)), K["turn"]); rel = lambda k: np.radians(np.clip(G1(np.degrees(np.arctan2(-g(k)[:, 0], -g(k)[:, 2])), 4), -70, 70)); med = lambda k: np.median(np.arctan2(-s["A_" + k][:, 0], -s["A_" + k][:, 2])); lz = lambda k: rel(k) - med(k)  # the cat's own frame: + left is +x there; its habit on the straight stretch is taken off
bend = np.clip(-K["bend"] * (lz("chestfwd") - lz("hipfwd")), -.5, .5); hyaw = np.clip(-K["head"] * (lz("headfwd") - lz("chestfwd")), -.8, .8); pit = lambda k: np.arcsin(np.clip(-s[k][:, 1] / np.linalg.norm(s[k], axis=1), -1, 1)); hp = np.clip(G1(pit(WHICH + "_headfwd") - np.median(pit("A_headfwd")), 4), -.2, .2)
jt = g("J"); tyaw = G1(np.arctan2(jt[:, 16, 0] - jt[:, 12, 0], jt[:, 16, 2] - jt[:, 12, 2]), 5); tyaw = np.clip(tyaw - np.median(tyaw), -.5, .5)
SG = np.sign(np.sum((yaw_of(hz(g("chestfwd") * [1, 0, 1]))) * 0 + 1)); mid = G1(hz(hips + shou) / 2, K["path"]); c0 = np.array([(T["HL"][0][0] + (T["FL"][1][0] + T["FR"][1][0]) / 2) / 2, 0, 0])  # the body's own middle between hips and shoulders
st = {}  # per leg: stances (first and last step down) and swings between them
for nme, q in SRC.items(): l, c = nd.label(down[:, q]); st[nme] = [(np.where(l == i)[0][0], np.where(l == i)[0][-1]) for i in range(1, c + 1)]


def body(i, a=None, sw=None):  # turns and shifts of pelvis, loin, chest, before the legs; a: how far forward each paw is (-1..1), sw: how much each is in the air
    a = a or dict.fromkeys(LEG, 0.); sw = sw or dict.fromkeys(LEG, 0.); R = Ry(th[i]); left = R @ np.array([0, 0, 1.]); side = K["sway"] * (sw["HR"] + sw["FR"] - sw["HL"] - sw["FL"]) / 2; o = mid[i] + left * side + [0, K["height"], 0]; L = lambda p: o + R @ (np.asarray(p) - c0)
    py = -bend[i] / 2 - np.radians(K["pelvis_yaw"]) * (a["HL"] - a["HR"]) / 2; cy = bend[i] / 2 - np.radians(K["chest_yaw"]) * (a["FL"] - a["FR"]) / 2; roll = np.radians(K["pelvis_roll"]) * (sw["HL"] - sw["HR"]); Rr = rotv([1, 0, 0], np.degrees(roll))
    B = {}; jp, jc = np.array(J["spine"][1]), np.array(J["spine"][2]); Rp = R @ Ry(py) @ Rr; Rc = R @ Ry(cy); B[1] = (R, o - R @ c0); B[0] = (Rp, L(jp) - Rp @ jp); B[2] = (Rc, L(jc) - Rc @ jc); return B


ap = lambda B, p: B[0] @ np.asarray(p, float) + B[1]; PAR = dict(FL=2, FR=2, HL=0, HR=0); TOP = dict(FL=1, FR=1, HL=0, HR=0)
curve = lambda k: PchipInterpolator(*np.array(k, float).T); CH, CF, HS, FS = curve(K["hind"]), curve(K["fore"]), curve(K["hind_swing"]), curve(K["fore_swing"]); TS = {k: curve(v) for k, v in K["toe_swing"].items()}
def centre(q):  # the middle of the smallest circle around the points
    p = q.mean(0)
    for k in range(1, 400): p = p + (q[np.argmax(((q - p) ** 2).sum(1))] - p) / (k + 1)
    return p


def lay():  # each landing: the paw's place (toe joint) and facing: the middle of the ground the leg must cover while it is down
    out = {}
    for nme in LEG:
        out[nme] = []; tj = T[nme][-2] - [K["ahead"][nme[0]], 0, 0]
        for a, b in st[nme]: q = np.array([ap(B0[i][PAR[nme]], tj) for i in range(a, b + 1)]); p = centre(q); p[1] = tj[1]; f = B0[(a + b) // 2][PAR[nme]][0] @ np.array([-1, 0, 0.]); out[nme].append((p, np.arctan2(f[2], -f[0])))
    if K["apart"]:   # a paw lands on its own side of its partner that is down at the time
        for l, r in (("FL", "FR"), ("HL", "HR")):
            for t, n1, k in sorted((st[q][k][0], q, k) for q in (l, r) for k in range(len(st[q]))):
                n2 = r if n1 == l else l; sg = 1 if n1 == l else -1
                for m, (a, b) in enumerate(st[n2]):
                    if a <= t <= b or (a > t and a <= st[n1][k][1]):
                        R = B0[max(t, a)][PAR[n1]][0]; side = R @ np.array([0, 0, 1.]) * sg; side[1] = 0; fw = R @ np.array([1., 0, 0]); d = out[n1][k][0] - out[n2][m][0]; gap = K["apart"] * (1 - STEP((abs(d @ fw) - .12) / .14)); miss = gap - d @ side
                        if miss > 0 and a <= t: out[n1][k] = (out[n1][k][0] + side * miss, out[n1][k][1])
    return out


B0 = [body(i) for i in range(n)]
smooth = lambda t: (lambda q: q * q * (3 - 2 * q))(t ** K["pace"])   # quick away, slow to land


def foot(nme, i):  # toe joint, facing, lean of the segment above it, toe curl, in the air (0..1)
    S, P = st[nme], place[nme]; H = nme[0] == "H"
    for k, (a, b) in enumerate(S):
        if a <= i <= b: return P[k][0], P[k][1], float((CH if H else CF)((i - a) / max(b - a, 1))), 0., 0.
        if i < a:
            if k == 0: return P[0][0], P[0][1], float((CH if H else CF)(0)), 0., 0.
            e = S[k - 1][1]; t = (i - e) / (a - e); u = smooth(t); p = P[k - 1][0] * (1 - u) + P[k][0] * u; far = np.linalg.norm(P[k][0] - P[k - 1][0]); p = p + [0, K["lift"] * min(1, .45 + far) * np.sin(np.pi * t ** .85) ** 1.2, 0]; p = p + K["bow"] * np.sin(np.pi * t) * (1 if nme[1] == "L" else -1) * (B0[i][PAR[nme]][0] @ np.array([0, 0, 1.])); dy = (P[k][1] - P[k - 1][1] + np.pi) % (2 * np.pi) - np.pi
            return p, P[k - 1][1] + dy * u, float((HS if H else FS)(t)), float(TS[nme[0]](t)), float(np.sin(np.pi * t))
    return P[-1][0], P[-1][1], float((CH if H else CF)(.5)), 0., 0.


def build():
    global place, FT, fa, sw
    place = lay()
    if FIX: place = {q: [(p + FIX["put"][q][k], f) for k, (p, f) in enumerate(place[q])] for q in LEG}
    FT = {nme: [foot(nme, i) for i in range(n)] for nme in LEG}; fa, sw = {}, {}
    for l, r in ((("FL", "FR"), ("HL", "HR")) if K["around"] else ()):   # a paw in the air goes around its partner on its own side
        s_ = np.array([B0[i][PAR[l]][0] @ [0, 0, 1.] for i in range(n)]); f_ = np.array([B0[i][PAR[l]][0] @ [1., 0, 0] for i in range(n)]); d = np.array([FT[l][i][0] - FT[r][i][0] for i in range(n)]); air = {q: np.clip(2 * np.array([FT[q][i][4] for i in range(n)]), 0, 1) for q in (l, r)}
        miss = np.clip(K["around"] * (1 - STEP((np.abs((d * f_).sum(1)) - .10) / .14)) - (d * s_).sum(1), 0, .35) * (np.abs((d * f_).sum(1)) < .24); tot = air[l] + air[r] + 1e-6
        for q, sg in ((l, 1), (r, -1)):
            push = G1(miss * air[q] / np.maximum(tot, 1), 1.5) * air[q]; FT[q] = [(FT[q][i][0] + sg * push[i] * s_[i],) + tuple(FT[q][i][1:]) for i in range(n)]
    if FIX: FT = {q: [(FT[q][i][0] + FIX["air"][q][i],) + tuple(FT[q][i][1:]) for i in range(n)] for q in LEG}
    for nme in LEG:
        top = np.array([ap(B0[i][PAR[nme]], T[nme][-2]) for i in range(n)]); d = np.array([FT[nme][i][0] for i in range(n)]) - top; f = np.array([B0[i][PAR[nme]][0] @ [-1, 0, 0] for i in range(n)]); fa[nme] = np.clip(G1((d * f).sum(1), 1.5) / .30, -1.2, 1.2); sw[nme] = G1([FT[nme][i][4] for i in range(n)], 1.5)


def pose(i):  # every bone's turn and shift, the joints, and how far each leg is asked to reach
    a, w = {k: fa[k][i] for k in LEG}, {k: sw[k][i] for k in LEG}; B = body(i, a, w); A, b = np.zeros((NB, 3, 3)), np.zeros((NB, 3)); JT, rch = {}, {}
    for k in (0, 1, 2): A[k], b[k] = B[k]
    par = B[2]
    for k in range(3):  # neck and head: a third of the head's turn each
        jn = J["spine"][3 + k]; R = par[0] @ Ry(hyaw[i] / 3) @ rotv([0, 0, 1], -np.degrees(hp[i]) / 3); par = (R, ap(par, jn) - R @ jn); A[3 + k], b[3 + k] = par
    q = [ap(B[0], T["tail"][0])]
    for k in range(4): d0, dT = J["tail"][k + 1] - J["tail"][k], T["tail"][k + 1] - T["tail"][k]; R = B[0][0] @ Ry(tyaw[i] * (k + 1) / 4) @ turn(d0, dT); A[6 + k], b[6 + k] = R, q[-1] - R @ J["tail"][k]; q.append(q[-1] + R @ d0)
    JT["tail"] = np.array(q)
    for nme, i0 in LEG.items():
        P0 = B[PAR[nme]]; Rp = P0[0]; r, t = J[nme], T[nme]; ln = np.linalg.norm(np.diff(r, axis=0), axis=1); p, fy, lean, curl, _ = FT[nme][i]; X = []; front = nme[0] == "F"
        if front: top = ap(P0, t[0]); R = Rp @ rotv([0, 0, 1], -np.degrees(K["scapula"] * a[nme] / ln[0])) @ turn(r[1] - r[0], t[1] - t[0]); A[i0], b[i0] = R, top - R @ r[0]; X = [top, top + R @ (r[1] - r[0])]; j = 1
        else: X = [ap(P0, t[0])]; j = 0
        Rf = Ry(fy); al = np.radians(lean); up = p + ln[j + 2] * (Rf @ np.array([np.sin(al), np.cos(al), 0])); far = np.linalg.norm(up - X[-1]) / (ln[j] + ln[j + 1])
        if FT[nme][i][4] > 0 and far > .93: e = (X[-1] - up) * (1 - (.93 + .03 * np.tanh((far - .93) / .03)) / far); up, p = up + e, p + e; far = np.linalg.norm(up - X[-1]) / (ln[j] + ln[j + 1])   # a paw in the air is never sent further than the leg
        rch[nme] = far; sgz = 1 if nme[1] == "L" else -1; v_ = FIX["out"][nme][i] if FIX else 0.
        m = two_bone(X[-1], up, ln[j], ln[j + 1], Rp @ (np.array([1., 0, sgz * (.1 + v_)]) if front else np.array([-1., 0, sgz * (.15 + v_)]))); up = m + ln[j + 1] * unit(up - m); tip = p + ln[j + 3] * (Rf @ (rotv([0, 0, 1], curl) @ unit(t[-1] - t[-2]))); X += [m, up, p, tip]
        for k in range(j, j + 4): fr = Rp if k < j + 2 else Rf; R = fr @ turn(r[k + 1] - r[k], fr.T @ (X[k + 1] - X[k])); A[i0 + k], b[i0 + k] = R, X[k] - R @ r[k]
        JT[nme] = np.array(X)
    return A, b, JT, rch


trimmed = added = 0; FIX = None   # FIX: what keeps the legs apart (mode "part"): shifts of the places, of paws in the air, and how far elbows and knees turn out
CACHE = OUT + "/steps_%s.json" % WHICH; done = MODE != "check" and os.path.exists(CACHE)   # the settled steps are kept by the check
if done: q = json.load(open(CACHE)); st, trimmed, added = {k: [tuple(e) for e in v] for k, v in q["st"].items()}, q["trimmed"], q["added"]; build()
for _ in range(0 if done else 30):   # the source's own rule: a paw lifts when the leg can no longer reach it (and lands when it can)
    build(); rr = [pose(i)[3] for i in range(n)]; again = False
    for nme in LEG:
        for k, (a, b) in enumerate(st[nme]):
            a2, b2 = a, b
            if rr[a][nme] > K["most"] and b - a > 5 and k > 0: a2 = a + (1 if rr[a][nme] < 1 else 2)
            if rr[b][nme] > K["most"] and b2 - a2 > 5 and k < len(st[nme]) - 1: b2 = b - (1 if rr[b][nme] < 1 else 2)
            if (a2, b2) != (a, b): st[nme][k] = (a2, b2); again = True; trimmed += (a2 - a) + (b - b2)
        for k, (a, b) in enumerate(st[nme]):   # out of reach in the middle of a long stance: one more step there
            o = [i for i in range(a + 14, b - 5) if rr[i][nme] > .97]
            if o and not again: st[nme][k:k + 1] = [(a, o[0] - 9), (o[0], b)]; added += 1; again = True; break
    if not again: break
if not done: json.dump(dict(st={k: [[int(e) for e in q] for q in v] for k, v in st.items()}, trimmed=int(trimmed), added=added), open(CACHE, "w"))
first = int(round(float(g("t0")) * 30)); steps = range(first, min(first + 240, n)); PARTS = OUT + "/part_%s.npz" % WHICH
if os.path.exists(PARTS) and MODE not in ("check", "part"): q = np.load(PARTS); FIX = {k: {l: q[k + "_" + l] for l in LEG} for k in ("put", "air", "out")}; build()
def skinned(i): A, b, JT, _ = pose(i); M = np.concatenate([A, b[:, :, None]], 2).reshape(NB, 12); Q = (W @ M).reshape(-1, 3, 4); return np.einsum("vij,vj->vi", Q[:, :, :3], V) + Q[:, :, 3], JT
def widest():  # the largest each triangle gets, so stretched skin is drawn as densely as the rest
    A = 0
    for i in list(steps)[::24]: Y, _ = skinned(i); v = Y[F]; A = np.maximum(A, np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1))
    return A


def buried(Y, P, n_, h=.0033, cell=.01, F=F, axes=(2, 1)):  # is a point 1 mm off the skin inside the body? Counts the surfaces a straight line crosses on its way out, along two axes; the body is closed, so no edge can fool it
    X = P + n_ * h; ok = np.ones(len(X), bool)
    for ax in axes:
        I = np.where(ok)[0]
        if not len(I): break
        ab = [e for e in range(3) if e != ax]; q = X[I]; o0 = q[:, ab].min(0) - cell; nx, ny = np.ceil((q[:, ab].max(0) - o0) / cell).astype(int) + 2; pc = ((q[:, ab] - o0) / cell).astype(int); want = np.zeros((nx, ny), bool); want[pc[:, 0], pc[:, 1]] = True
        T2 = Y[:, ab][F]; lo_, hi_ = np.floor((T2.min(1) - o0) / cell).astype(int), np.floor((T2.max(1) - o0) / cell).astype(int); m = np.where((hi_ >= 0).all(1) & (lo_[:, 0] < nx) & (lo_[:, 1] < ny))[0]; lo_, hi_ = np.maximum(lo_[m], 0), np.minimum(hi_[m], [nx - 1, ny - 1]); sp = hi_ - lo_ + 1; f, c = [], []
        for u in range(sp[:, 0].max()):
            for v in range(sp[:, 1].max()): k = np.where((sp[:, 0] > u) & (sp[:, 1] > v))[0]; x, y = lo_[k, 0] + u, lo_[k, 1] + v; g_ = want[x, y]; f.append(m[k[g_]]); c.append((x * ny + y)[g_])
        f, c = np.concatenate(f), np.concatenate(c); od = np.argsort(c, kind="stable"); f, c = f[od], c[od]; key = pc[:, 0] * ny + pc[:, 1]; l_, r_ = np.searchsorted(c, key), np.searchsorted(c, key, "right"); ln = r_ - l_; p = np.repeat(np.arange(len(q)), ln); f = f[np.repeat(l_ - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(ln.sum())]; t, o = Y[F[f]], q[p]; a_, b_ = ab
        cr = lambda u, v: (t[:, v, a_] - t[:, u, a_]) * (o[:, b_] - t[:, u, b_]) - (t[:, v, b_] - t[:, u, b_]) * (o[:, a_] - t[:, u, a_]); w0, w1, w2 = cr(1, 2), cr(2, 0), cr(0, 1); s_ = w0 + w1 + w2; hit = ((w0 > 0) & (w1 > 0) & (w2 > 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0)); hit &= (w0 * t[:, 0, ax] + w1 * t[:, 1, ax] + w2 * t[:, 2, ax]) / np.where(s_ == 0, 1, s_) > o[:, ax]
        ok[I] = np.bincount(p[hit], (np.sign(s_) * (1 if ax == 2 else -1))[hit], minlength=len(q)) >= 1
    return ok


if MODE == "part":  # keeps the legs apart by their own skin: the paw in the air goes out, or a later paw is laid further out; high up, elbows and knees turn out
    from scipy.spatial import cKDTree
    GAP, top = K.get("gap", .010), np.argmax(W, 1); N0 = normals(V, F); near = lambda m, s_: np.where(m)[0][::s_]
    def rim(m): f = F[(m[F].any(1)) & (~m[F].all(1))]; r = np.zeros(len(V), bool); r[f[m[f]]] = True; return r
    leg = {q: np.isin(top, range(i0 + 1, i0 + 5) if q[0] == "F" else range(i0, i0 + 4)) for q, i0 in LEG.items()}; low_ = {q: np.isin(top, range(i0 + (2 if q[0] == "F" else 1), i0 + (5 if q[0] == "F" else 4))) for q, i0 in LEG.items()}; Yst = z["V"]; belly = (top < 6) & (Yst[:, 1] < .62)
    band = lambda r, m: cKDTree(V[r]).query(V[m], distance_upper_bound=.035)[0] < .035   # the rim as a band about 1 cm wide, so that thinning the points cannot hide it
    A_, B_ = {q: near(low_[q], 9) for q in LEG}, {**{q: near(leg[q], 4) for q in LEG}, "belly": near(belly, 6)}; RM = {**{q: band(rim(leg[q]), B_[q]) for q in LEG}, "belly": band(rim(top < 6), B_["belly"])}
    pre = lambda idx: (W[idx].astype(np.float32), np.concatenate([V[idx], np.ones((len(idx), 1))], 1).astype(np.float32), N0[idx].astype(np.float32)); PA, PB = {q: pre(v) for q, v in A_.items()}, {q: pre(v) for q, v in B_.items()}; say("points", {q: len(v) for q, v in A_.items()}, {q: len(v) for q, v in B_.items()})
    def part_of(M, p, nrm=False):
        w, h, n0 = p; Q = (w @ M.astype(np.float32)).reshape(-1, 3, 4); y = (Q * h[:, None]).sum(2); return (y, unit((Q[:, :, :3] * n0[:, None]).sum(2))) if nrm else y
    W32, V32 = W.astype(np.float32), np.concatenate([V, np.ones((len(V), 1))], 1).astype(np.float32)
    ys = z["V"]; NEARF = F[((ys[F][:, :, 1] < .8) & (ys[F][:, :, 0] > -.65) & (ys[F][:, :, 0] < .95)).all(1)]   # enough of the body for lines going sideways from the legs
    def gaps(i):  # signed gap of each pair and where on the leg: 0 at its top, 1 at the paw
        A, b, JT, _ = pose(i); M = np.concatenate([A, b[:, :, None]], 2).reshape(NB, 12); P = {q: part_of(M, PA[q]) for q in LEG}; T_ = {q: part_of(M, PB[q], True) for q in B_}; tr = {q: cKDTree(T_[q][0]) for q in B_}; res = {}
        for a_, b_ in [("FL", "FR"), ("FR", "FL"), ("HL", "HR"), ("HR", "HL")] + [(q, "belly") for q in LEG]:
            if b_ == "belly" and a_ == "FL": Yf = ((W32 @ M.astype(np.float32)).reshape(-1, 3, 4) * V32[:, None]).sum(2)
            d, j = tr[b_].query(P[a_], k=3); sg = np.einsum("vkc,vkc->vk", P[a_][:, None] - T_[b_][0][j], T_[b_][1][j]); inn = (sg < 0).all(1) & ((-sg[:, 0] > .7 * d[:, 0]) | (d[:, 0] < .013)) & ~RM[b_][j].any(1)
            if b_ == "belly" and inn.any(): I = np.where(inn)[0]; inn[I] = buried(Yf, P[a_][I], part_of(M, tuple(e[I] for e in PA[a_]), True)[1], F=NEARF, axes=(2,)) & (d[I, 0] < .10)
            g_ = np.where(inn, -d[:, 0], d[:, 0] + (9 if b_ == "belly" else 0) + 9 * RM[b_][j].any(1)); m = g_.argmin(); X = JT[a_]; res[(a_, b_)] = (g_[m], float(np.clip((X[0 if a_[0] == "H" else 1][1] - P[a_][m][1]) / (X[0 if a_[0] == "H" else 1][1] - X[-2][1]), 0, 1)))
        return res, JT
    side = {q: G1(np.array([B0[i][PAR[q]][0] @ [0, 0, 1.] for i in range(n)]) * [1, 0, 1], 6) * (1 if q[1] == "L" else -1) for q in LEG}; side = {q: unit(v) for q, v in side.items()}
    put, air, out = {q: np.zeros(len(st[q])) for q in LEG}, {q: np.zeros(n) for q in LEG}, {q: np.zeros(n) for q in LEG}; at = {q: np.full(n, -1) for q in LEG}; win = {q: np.zeros(n) for q in LEG}
    for q in LEG:
        for k, (a, b) in enumerate(st[q]): at[q][a:b + 1] = k
        for (a, b), (c, d) in zip(st[q], st[q][1:]): t = np.arange(b + 1, c); win[q][t] = STEP(np.minimum(t - b, c - t) / max(1.5, min(4., (c - b) / 2.5)))
    env = lambda x: G1(nd.maximum_filter1d(x, 9), 1.6)   # smooth, and nowhere less than what is asked
    def fix(): return dict(put={q: np.array([side[q][(a + b) // 2] * put[q][k] for k, (a, b) in enumerate(st[q])]) for q in LEG}, air={q: side[q] * (env(air[q]) * win[q])[:, None] for q in LEG}, out={q: env(out[q]) for q in LEG})
    look = list(steps); RAW = OUT + "/part_raw_%s.npz" % WHICH
    if len(sys.argv) > 5 and os.path.exists(RAW): q = np.load(RAW); put, air, out = ({l: q[k + l] for l in LEG} for k in ("p_", "a_", "o_"))   # goes on from the last round
    ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    for it in range(ROUNDS):
        FIX = fix(); build(); worst, asks = {}, 0; eo, ea = {q: env(out[q]) for q in LEG}, {q: env(air[q]) * win[q] for q in LEG}; new_put = {q: np.zeros(len(st[q])) for q in LEG}; again = []
        for i in look:
            res, JT = gaps(i); hit = False
            for (a_, b_), (g_, fr) in res.items():
                worst[(a_, b_)] = min(worst.get((a_, b_), 9), g_); want = GAP if b_ != "belly" else .003; miss = want - g_
                if miss > -.008: hit = True
                if miss <= 0: continue
                asks += 1
                if b_ == "belly" or fr < .5:   # high on the leg: turn the elbow or knee out
                    for q in ([a_] if b_ == "belly" else [a_, b_]):
                        X = JT[q]; j = 1 if q[0] == "H" else 2; ax = unit(X[j + 1] - X[j - 1]); r = max(np.linalg.norm(np.cross(X[j] - X[j - 1], ax)), .05); out[q][i] = max(out[q][i], min(eo[q][i] + miss * (1 if b_ == "belly" else .5) / r, K.get("out_most", .6)))
                    if b_ == "belly" and eo[a_][i] > .9 * K.get("out_most", .6) and win[a_][i] > .5: air[a_][i] = max(air[a_][i], min(ea[a_][i] + miss, K.get("air_most", .14)))   # the knee is out as far as it goes: the lifted paw goes out too
                    elif b_ == "belly" and eo[a_][i] > .9 * K.get("out_most", .6) and at[a_][i] >= 0 and put[a_][at[a_][i]] < K.get("put_most", .10): new_put[a_][at[a_][i]] = max(new_put[a_][at[a_][i]], min(miss, .03))
                else:
                    fly = [q for q in (a_, b_) if win[q][i] > .5]
                    if fly:
                        for q in fly: air[q][i] = max(air[q][i], ea[q][i] + miss / len(fly) / max(fr, .5))
                    else:   # both down, or one just leaving or landing: the place that was taken later
                        k_ = {q: at[q][i] if at[q][i] >= 0 else min((abs(e - i), k) for k, ab in enumerate(st[q]) for e in ab)[1] for q in (a_, b_)}; 
                        for q in (a_, b_): new_put[q][k_[q]] = max(new_put[q][k_[q]], miss / 2 / max(fr, .5))
            if hit: again.append(i)
        for q in LEG: put[q] += new_put[q]
        np.savez(RAW, **{k + l: v[l] for k, v in (("p_", put), ("a_", air), ("o_", out)) for l in LEG})
        say("round", it, "steps looked at", len(look), "asks", asks, {"%s-%s" % p: round(v * U * 1000, 1) for p, v in worst.items() if v < .06}, "| most: place %.0f mm, air %.0f mm, out %.2f" % (max(v.max() for v in put.values()) * U * 1000, max(np.abs(v).max() for v in air.values()) * U * 1000, max(v.max() for v in out.values())))
        if not asks and look != list(steps): look = list(steps); continue
        if not asks: break
        look = sorted({e for i in again for e in range(i - 2, i + 3) if e in steps}) 
    FIX = fix(); build(); np.savez(PARTS, **{k + "_" + q: v[q] for k, v in FIX.items() for q in LEG})
    for q in LEG: print(q, "places moved out (mm):", [int(round(e * U * 1000)) for e in put[q]], "| most in the air %.0f mm" % (np.linalg.norm(FIX["air"][q], axis=1).max() * U * 1000), "| elbow or knee out at most %.0f degrees" % np.degrees(np.arctan(FIX["out"][q].max())))
if MODE == "skin":   # the skin itself: paws that slide or sink, and how far it is stretched
    tri = F[::3]; e = lambda Y: np.linalg.norm(np.cross(Y[tri[:, 1]] - Y[tri[:, 0]], Y[tri[:, 2]] - Y[tri[:, 0]]), axis=1); a0 = np.maximum(e(V), 1e-9); part = np.argmax(W[tri[:, 0]], 1); pads = {}
    Ys = z["V"].astype(float)   # the stand: which points touch the floor
    for nme, i0 in LEG.items(): q = i0 + (4 if nme[0] == "F" else 3); m = np.argmax(W, 1) == q; pads[nme] = np.where(m & (Ys[:, 1] < np.percentile(Ys[m, 1], 12)))[0]
    rec = {k: [] for k in LEG}; low, small, big = [], [], []; sel = list(steps)[::int(sys.argv[5]) if len(sys.argv) > 5 else 2]
    for i in sel:
        Y, _ = skinned(i); q = e(Y) / a0; w = a0 / a0.sum(); small.append((w * (q < .35)).sum()); big.append((w * (q > 2.5)).sum()); low.append(Y[:, 1].min())
        for nme in LEG: rec[nme].append(Y[pads[nme]].mean(0))
    print("lowest point of the whole skin: %.1f mm (worst), %.1f mm (median)" % (min(low) * U * 1000, np.median(low) * U * 1000)); print("skin squeezed below 0.35 of its area: worst %.2f%%, stretched over 2.5 times: worst %.2f%%" % (100 * max(small), 100 * max(big)))
    for nme in LEG:
        X = np.array(rec[nme]); dr, hh = [], []
        for a, b in st[nme]:
            m = [k for k, i in enumerate(sel) if a <= i <= b]
            if len(m) > 1: q = X[m]; dr.append(np.linalg.norm((q - q[0])[:, [0, 2]], axis=1).max()); hh.append((q[:, 1] - Ys[pads[nme], 1].mean()).tolist())
        hh = np.concatenate(hh); say(nme, "stances", len(dr), "pad slides at most %.2f mm" % (max(dr) * U * 1000), "pad height %.1f..%.1f mm" % (hh.min() * U * 1000, hh.max() * U * 1000))
if MODE in ("touch", "close"):  # W4 on the skin itself: does any part of a lower leg get inside another leg or the belly, and how deep
    from scipy.spatial import cKDTree
    top = np.argmax(W, 1); low_ = {n: np.isin(top, range(i0 + (2 if n[0] == "F" else 1), i0 + (5 if n[0] == "F" else 4))) for n, i0 in LEG.items()}; legs = {n: np.isin(top, range(i0 + 1, i0 + 5) if n[0] == "F" else range(i0, i0 + 4)) for n, i0 in LEG.items()}; trunk = top < 6
    def rim(m): f = F[(m[F].any(1)) & (~m[F].all(1))]; r = np.zeros(len(V), bool); r[f[m[f]]] = True; return r   # a patch is open where it joins the rest: nearest points on its rim say nothing
    rims = {**{n: rim(legs[n]) for n in LEG}, "belly": rim(trunk)}; pairs = [("FL", "FR"), ("FR", "FL"), ("HL", "HR"), ("HR", "HL"), ("FL", "HL"), ("FR", "HR"), ("HL", "FL"), ("HR", "FR")] + [(n, "belly") for n in LEG]
    def touch(Y, step=3):  # per pair: which points are buried, how deep, and the nearest the two come
        N = normals(Y, F); out = {}; tr = {b: cKDTree(Y[(trunk if b == "belly" else legs[b])][::2]) for b in [*LEG, "belly"]}
        IA = {a: np.where(low_[a])[0][::step] for a in LEG}; al_ = np.concatenate([IA[a] for a in LEG]); ba = np.split(buried(Y, Y[al_], N[al_]), np.cumsum([len(IA[a]) for a in LEG])[:-1])
        for a, bur in zip(LEG, ba):
            I = IA[a]; P = Y[I]; oth = [b for x, b in pairs if x == a and b != "itself"]; d = np.stack([tr[b].query(P)[0] for b in oth]); who = d.argmin(0); far = d.min(0) > .12; h_ = np.where(bur)[0]
            if len(h_):   # a joint that folds is buried in its own leg: the nearest skin facing the other way is its own
                w_ = np.where(legs[a])[0][::2]; dd, jj = cKDTree(Y[w_]).query(P[h_], k=400); op = np.einsum("vj,vkj->vk", N[I[h_]], N[w_[jj]]) < -.2; dd[~op] = 9; far[h_] |= dd.min(1) < d.min(0)[h_]
            for k, b in enumerate(oth): m = bur & (who == k) & ~far; out[(a, b)] = (I[m], d[k][m], d[k].min(), len(P))
            m = bur & far; out[(a, "itself")] = (I[m], d.min(0)[m], 9., len(P))
        return out
    pairs += [(n, "itself") for n in LEG]
if MODE == "touch":
    if sys.argv[5] == "try":  # is the test itself right: a ball in a box's place - points of the skin pushed 1 cm in must read as buried, pushed 1 cm out as free
        Y = z["V"].astype(float); N = normals(Y, F); I = np.random.default_rng(0).choice(np.where(top < 3)[0], 3000, False); print("pushed in, read as buried: %.1f%%" % (100 * buried(Y, Y[I], N[I], -.03).mean()), "| pushed out, read as buried: %.1f%%" % (100 * buried(Y, Y[I], N[I], .03).mean())); say("test tried")
    elif sys.argv[5] == "still":  # the measure's own error: no leg crosses anything in either
        for name, Y in (("standing", z["V"].astype(float)), ("as photographed", V)): print(name, {"%s in %s" % p: "%d points, %.1f mm" % (len(q[0]), q[1].max() * U * 1000) for p, q in touch(Y).items() if len(q[0])} or "nothing inside anything")
    else:
        ks = list(range(int(sys.argv[5]), min(len(steps), int(sys.argv[7]) if len(sys.argv) > 7 else 999), int(sys.argv[6]))); got = {p: [] for p in pairs}
        for k in ks:
            for p, q in touch(skinned(steps[k])[0], 4).items(): got[p].append((len(q[0]) / q[3], q[1].max() if len(q[0]) else 0., min(q[2], 9)))
        for p in pairs:
            g = np.array(got[p]); bad = np.where(g[:, 1] * U > .001)[0]
            if len(bad) or (g[:, 2].min() < 9 and g[:, 2].min() * U < .02): say(*p, "nearest %.0f mm" % (g[:, 2].min() * U * 1000), "| inside in", len(bad), "of", len(ks), "steps, deepest %.1f mm, at most %.1f%% of the lower leg" % (g[:, 1].max() * U * 1000, 100 * g[:, 0].max()), "| steps", [(ks[q], round(g[q, 1] * U * 1000, 1)) for q in bad])
if MODE == "close":  # named steps from the front, below and both sides; what the measure calls inside is red
    dr = Drawer(V, F, 520_000, area=widest()); out = []; X = float(sys.argv[6]) if len(sys.argv) > 6 else -.4
    for k in [int(q) for q in sys.argv[5].split(",")]:
        i = steps[k]; Y, _ = skinned(i); q = touch(Y, 1); col = np.full((len(V), 3), 235.)
        for u in q.values(): col[u[0]] = (40, 40, 255)
        dr.pose((Y - mid[i]) @ Ry(th[i]), col); im = np.hstack([dr.view(a, e, c, 2.2, 420, 420) for a, e, c in ((90 if X < 0 else -90, 0, [X, .2, 0]), (0, -89, [X, .1, 0]), (0, -20, [X, .2, 0]), (180, -20, [X, .2, 0]))]); cv2.putText(im, "step %d" % k, (8, 24), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); out.append(im)
    cv2.imwrite(OUT + "/close_%s.jpg" % WHICH, np.vstack(out), [1, 90]); say("close", len(out))
COAT = sys.argv[-1] == "coat"; TAG = WHICH + "_coat" * COAT


def drawer(N):  # plain grey, or the coat on its own fixed points
    if not COAT: return Drawer(V, F, N, area=widest())
    dr = Drawer(V, F, 10); q = np.load(OUT + "/../coat/points.npz"); m = int(N * 2.2); dr.fi, dr.bc = q["fi"][:m].astype(int), q["bc"][:m]; col = torch.from_numpy(np.load(OUT + "/../coat/coat.npz")["rgb"][:m, ::-1].astype(np.float32)); put_ = dr.pose
    def pose_(Y, c=None): put_(Y); dr.c = col; return dr
    dr.pose = pose_; dr.lit = (.62, .42, [-.25, .72, .65]); return dr


if MODE == "sheet":  # still pictures: every tenth frame from both sides and below
    k0, kk = int(sys.argv[5]), int(sys.argv[6]); fr = list(range(0, len(steps), 10))[k0::kk]; dr = drawer(420_000); out = []
    for q in fr:
        i = steps[q]; Y, JT = skinned(i); R = Ry(th[i]); Yl = (Y - mid[i]) @ R; dr.pose(Yl); im = np.vstack([dr.view(a, e, [-.05, .42 if e in (0, 6) else .3, 0], 1.12, 400, h) for a, e, h in ((0, 0, 260), (180, 0, 260), (0, -89, 190), (215, -18, 300), (-90, 6, 260))]); cv2.putText(im, "%.1f s" % (q / 30), (8, 24), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); cv2.imwrite(OUT + "/sheet_%s_%03d.png" % (TAG, q), im)
    say("sheet part", k0, len(fr), "frames")
CAMS = ((0, 7, [-.05, .42, 0], .80, "from its left"), (125, 9, [-.05, .42, 0], .80, "from its front right"))
if MODE == "draw":  # the clip's frames: two cameras that follow the cat smoothly; the floor's lines stand still in the room
    k0, kk = int(sys.argv[5]), int(sys.argv[6]); dr = drawer(520_000); slow = G1(th, 30); cen = G1(mid, 10); Sz, Hz = 720, 480; os.makedirs(OUT + "/frames_" + TAG, exist_ok=True); gl = np.arange(-60, 60) * .5
    for q in range(k0, len(steps), kk):
        if os.path.exists(OUT + "/frames_%s/%03d.jpg" % (TAG, q)): continue   # picks up where it stopped
        i = steps[q]; Y, _ = skinned(i); R = Ry(slow[i]); Yl = (Y - cen[i]) @ R; dr.pose(Yl); out = []
        for az, el, c, kz, name in CAMS:
            M = rot(az, el).numpy(); c = np.array(c); px = lambda P: np.stack([((P - c) @ M.T)[:, 0] * kz * Sz / 2 + Sz / 2, Hz / 2 - ((P - c) @ M.T)[:, 1] * kz * Sz / 2], 1); bg = np.full((Hz, Sz, 3), 46, np.uint8)
            for ax in (0, 2):
                g_ = gl[np.abs(gl - cen[i][ax]) < 5]; P0, P1 = np.zeros((len(g_), 3)), np.zeros((len(g_), 3)); P0[:, ax] = P1[:, ax] = g_ - cen[i][ax]; P0[:, 2 - ax], P1[:, 2 - ax] = -5, 5
                for u, v in zip(px(P0 @ R), px(P1 @ R)): cv2.line(bg, tuple(int(e) for e in u), tuple(int(e) for e in v), (74, 74, 74), 1, cv2.LINE_AA)
            sh = px(Yl[::6] * [1, 0, 1]).astype(int); ok = (sh[:, 0] >= 0) & (sh[:, 0] < Sz) & (sh[:, 1] >= 0) & (sh[:, 1] < Hz); m = np.zeros((Hz, Sz), np.uint8); m[sh[ok, 1], sh[ok, 0]] = 255; m = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5))), (0, 0), 4) / 255.; bg = (bg * (1 - .55 * m[..., None])).astype(np.uint8)
            im = dr.view(az, el, c, kz, Sz, Hz, bg=bg); cv2.putText(im, name, (14, 30), 0, .7, (235, 235, 235), 1, cv2.LINE_AA); out.append(im)
        cv2.imwrite(OUT + "/frames_%s/%03d.jpg" % (TAG, q), np.hstack(out), [1, 95])
    say("drawn", k0, kk)
if MODE == "clip":
    import glob, shutil, imageio.v2 as iio
    fs = sorted(glob.glob(OUT + "/frames_%s/*.jpg" % TAG)); assert len(fs) == len(steps), len(fs); w = iio.get_writer(OUT + "/walk_%s.mp4" % TAG, fps=30, codec="libx264", quality=8, macro_block_size=4, pixelformat="yuv420p"); ims = [cv2.imread(f) for f in fs]; [w.append_data(q[:, :, ::-1]) for q in ims]; w.close()
    cv2.imwrite(OUT + "/walk_%s_frames.jpg" % TAG, np.vstack([np.hstack([ims[k][:, 720 * s_:720 * (s_ + 1)][60:460, 40:700] for k in range(45, 45 + 6 * 4, 4)]) for s_ in (0, 1)]), [1, 88]); shutil.rmtree(OUT + "/frames_" + TAG); say("clip", len(ims))
if MODE == "join":
    import glob
    fs = sorted(glob.glob(OUT + "/sheet_%s_*.png" % TAG)); ims = [cv2.imread(f) for f in fs]
    for k in range(0, len(ims), 6): cv2.imwrite(OUT + "/look_%s_%d.jpg" % (TAG, k // 6), np.hstack(ims[k:k + 6]), [1, 86])
    [os.remove(f) for f in fs]; say("joined", len(ims))
if MODE in ("check", "part"):
    R = [pose(i) for i in steps]; say(WHICH, "steps", len(R), "facing turns %.0f degrees" % np.degrees(th[steps[-1]] - th[steps[0]]), "bend %.0f..%.0f" % tuple(np.degrees([bend.min(), bend.max()])), "head %.0f..%.0f" % tuple(np.degrees([hyaw.min(), hyaw.max()])), "stance steps given up to reach: %d of %d" % (trimmed, sum(b - a + 1 for q in st.values() for a, b in q) + trimmed), "steps added: %d" % added)
    for nme in LEG:
        r = np.array([q[3][nme] for q in R]); X = np.array([q[2][nme] for q in R]); j = 1 if nme[0] == "F" else 0; u, v = unit(X[:, j + 1] - X[:, j]), unit(X[:, j + 2] - X[:, j + 1]); fl = 180 - np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1))); v3 = np.abs(np.diff(X[:, j + 1], n=2, axis=0)).max(1) * U * 1000
        dn = np.array([FT[nme][i][4] == 0 for i in steps]); say(nme, "reach max %.3f, over 0.97 in %d steps" % (r.max(), (r > .97).sum()), "| elbow or knee angle %.0f..%.0f" % (fl.min(), fl.max()), "| largest jump %.1f degrees a step, %.0f mm" % (np.abs(np.diff(fl)).max(), v3.max()), "| paw fore-aft %.2f..%.2f" % (fa[nme].min() * .3, fa[nme].max() * .3), "| down %.2f" % dn.mean())
        if nme[1] == "L":   # how close the two paws of a pair come, side to side, when they pass
            o = nme[0] + "R"; d = np.array([(FT[nme][i][0] - FT[o][i][0]) @ (B0[i][PAR[nme]][0] @ np.array([0, 0, 1.])) for i in steps]); e = np.array([np.linalg.norm((FT[nme][i][0] - FT[o][i][0])) for i in steps]); print("   pair", nme[0], "closest %.0f mm between paw middles, side to side at least %.0f mm" % (e.min() * U * 1000, d.min() * U * 1000))
            bad = np.where((e < .115) | (d < 0))[0]; print("   too close or crossed (step, left down, right down, apart mm, side mm, fore-aft mm):", [(int(k), int(FT[nme][steps[k]][4] == 0), int(FT[o][steps[k]][4] == 0), int(e[k] * U * 1000), int(d[k] * U * 1000), int(((FT[nme][steps[k]][0] - FT[o][steps[k]][0]) @ (B0[steps[k]][PAR[nme]][0] @ np.array([-1., 0, 0]))) * U * 1000)) for k in bad][::3][:26])
        if (r > .97).any(): print("   over reach at step (swing time or -1 when down, reach):", [(int(k), round(float(FT[nme][steps[k]][4]) if FT[nme][steps[k]][4] else -1, 2), round(float(r[k]), 2)) for k in np.where(r > .97)[0]][:14])

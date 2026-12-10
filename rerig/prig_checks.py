"""Checks P0 to P4 for an automatic rig on the home cat (PROTOCOL_CAT.md, "Puppeteer's automatic rig on the home
cat"). They need only a rig in a generic form, so the same code scores any rig:
  joints (n, 3) in the cat frame, parent (n,) with -1 for the root, weights (welded points, n).
A point follows joint j's turn about joint j's position, and every turn above it in the tree (linear blending, as
the page skins). Regions (body, head, tail, leg0..leg3) come from rerig/out/skel.json: they are cut from the mesh's
outline, not from any rig. The recorded poses (frames 500, 3000, 6000, 9000, as the re-rig's R1 used) are put on a
rig by fitting each joint's own rigid move to version 25's posed points.
  python prig_checks.py round2            the earlier re-rig's round 2 (a known failure: thin knees, chest sheet)
  python prig_checks.py RIG.txt [NAME]    a RigNet-style rig file (joints / root / hier / skin lines)
Writes rerig/out/prig_NAME.json and pictures. CPU, under a minute."""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as cm  # noqa: E402

OUT = os.path.join(HERE, "out")
S = json.load(open(os.path.join(OUT, "skel.json")))
C, G = cm.cat(), cm.graft()
REST = C["pos"].astype(np.float64).copy(); REST[G["body_idx"].astype(np.int64)] += G["body_off"]
REST_G = G["pos"].astype(np.float64)
F = C["faces"].astype(np.int64)
REP, NW = cm.weld(REST)
UNIQ = np.unique(REP)                       # welded points, as indices into REST
REGION = np.array(S["region"], dtype=object)
FLOOR = S["floor_y"]                        # y is down: height = FLOOR - y
FW = REP[F]; FW = FW[(FW[:, 0] != FW[:, 1]) & (FW[:, 1] != FW[:, 2]) & (FW[:, 2] != FW[:, 0])]
E = cm.edges(FW)
LOG13 = np.log(1.3)
LEG_NAMES = ["front -x", "front +x", "hind -x", "hind +x"]
# P3's lines: the earlier re-rig's round 2, each leg's worse swing, its best leg (set from `prig_checks.py round2`
# before any other rig was scored). A rig must be under both on every leg, and its legs must really swing.
P3_SHARE, P3_CENTRE, P3_LEG_MOVE = 0.151, 0.198, 4.0


def to_puppeteer(X):
    """cat frame (y down, head at -z) -> y up, head at +z: a half turn about x"""
    return X * np.array([1.0, -1.0, -1.0])


from_puppeteer = to_puppeteer               # its own inverse


def read_rig(path):
    """RigNet-style text -> joints (cat frame), parent, dense weights on every point of REST (seam copies share)"""
    names, pos, root, hier, skin = [], [], None, [], {}
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "joints":
            names.append(w[1]); pos.append([float(v) for v in w[2:5]])
        elif w[0] == "root":
            root = w[1]
        elif w[0] == "hier":
            hier.append((w[1], w[2]))
        elif w[0] == "skin":
            skin[int(w[1])] = [(w[k], float(w[k + 1])) for k in range(2, len(w), 2)]
    ix = {n: i for i, n in enumerate(names)}
    parent = -np.ones(len(names), dtype=np.int64)
    for a, b in hier:
        parent[ix[b]] = ix[a]
    J = from_puppeteer(np.array(pos))
    Wd = np.zeros((len(REST), len(names)))
    if len(skin) != len(UNIQ):
        raise SystemExit("rig has skin rows for %d points, the welded mesh has %d" % (len(skin), len(UNIQ)))
    for v, row in skin.items():
        for n, x in row:
            Wd[UNIQ[v], ix[n]] = x
    Wd = Wd[REP]                             # seam copies take their original's weights
    return {"names": names, "J": J, "parent": parent, "W": Wd, "root": ix[root] if root in ix else int(np.argmin(parent))}


def round2_rig():
    """the earlier re-rig (22 bones, each from point a to point b) in the generic form: one joint per bone at its
    upper end. Leg bones hang from each other and from the chest or pelvis; body bones are kept as roots."""
    Wz = np.load(os.path.join(OUT, "weights.npz"))
    bones = S["bones"]; names = [b["name"] for b in bones]; bi = {n: i for i, n in enumerate(names)}
    J = np.zeros((len(bones), 3)); parent = -np.ones(len(bones), dtype=np.int64)
    for k, b in enumerate(bones):
        J[k] = b["a"]
    for p, nm in enumerate(LEG_NAMES):
        kind, side = nm.split()
        ids = [k for k, b in enumerate(bones) if b.get("leg") == p]
        jn = ["shoulder", "elbow", "wrist"] if kind == "front" else ["hip", "knee", "hock"]
        for k, n in zip(ids, jn):
            J[k] = S["joints"]["%s %s" % (n, side)]
        parent[ids[0]] = bi["chest"] if kind == "front" else bi["pelvis"]
        parent[ids[1]], parent[ids[2]] = ids[0], ids[1]
    Wd = np.zeros((len(REST), len(bones))); np.put_along_axis(Wd, Wz["idx"], Wz["w"], 1)
    return {"names": names, "J": J, "parent": parent, "W": Wd, "root": bi["pelvis"]}


def page_weights(Wd, keep=4, drop=0.02):
    """as the page skins: leaks under 2% dropped, at most 4 joints per point, renormalised"""
    W = np.where(Wd < drop, 0.0, Wd)
    if W.shape[1] > keep:
        cut = np.sort(W, 1)[:, -keep][:, None]
        W = np.where(W >= cut, W, 0.0)
    s = W.sum(1, keepdims=True)
    return np.where(s > 0, W / np.maximum(s, 1e-12), Wd / np.maximum(Wd.sum(1, keepdims=True), 1e-12))


def children(parent):
    ch = [[] for _ in parent]
    for k, p in enumerate(parent):
        if p >= 0:
            ch[p].append(k)
    return ch


def subtree(ch, j):
    out, todo = [], [j]
    while todo:
        k = todo.pop(); out.append(k); todo += ch[k]
    return out


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pose(rig, turns, X=None, W=None):
    """turns: {joint: 3x3 turn about that joint's rest position}; children follow. -> posed points"""
    R, t = transforms(rig, turns)
    return skin(R, t, REST if X is None else X, rig["W"] if W is None else W)


def stretch(X0, X1, e):
    l0 = np.linalg.norm(X0[e[:, 0]] - X0[e[:, 1]], axis=1); l1 = np.linalg.norm(X1[e[:, 0]] - X1[e[:, 1]], axis=1)
    ok = l0 > 1e-7
    return np.abs(np.log(np.maximum(l1[ok], 1e-12) / l0[ok]))


OLD_IDX, OLD_W = C["skin_idx"].astype(np.int64), C["skin_w"].astype(np.float64)
RECORDED = (500, 3000, 6000, 9000)


def v25_pose(frame):
    """version 25's points at a recorded frame (its own 25 bones, linear blending)"""
    _, A = cm.blobs("a2s_cat")
    T = A["bones"].astype(np.float64).reshape(-1, 25, 3, 4)[frame]
    out = np.zeros_like(REST)
    for k in range(OLD_IDX.shape[1]):
        Tk = T[OLD_IDX[:, k]]
        out += OLD_W[:, k, None] * (np.einsum("vik,vk->vi", Tk[:, :, :3], REST) + Tk[:, :, 3])
    return out


def transforms(rig, turns):
    """turns: {joint: 3x3 turn about that joint's rest position}; children follow -> R (n,3,3), t (n,3)"""
    n = len(rig["J"]); ch = children(rig["parent"])
    R = np.tile(np.eye(3), (n, 1, 1)); t = np.zeros((n, 3))
    order = [k for k in range(n) if rig["parent"][k] < 0]
    i = 0
    while i < len(order):
        order += ch[order[i]]; i += 1
    for j in order:
        p = rig["parent"][j]
        Rp, tp = (R[p], t[p]) if p >= 0 else (np.eye(3), np.zeros(3))
        Rl = turns.get(j, np.eye(3))
        R[j] = Rp @ Rl
        t[j] = Rp @ (rig["J"][j] - Rl @ rig["J"][j]) + tp
    return R, t


def skin(R, t, X, W):
    out = np.zeros_like(X)
    for j in range(len(R)):
        w = W[:, j]; m = w > 0
        if m.any():
            out[m] += w[m, None] * (X[m] @ R[j].T + t[j])
    return out


def fit(rig, Y):
    """each joint's own rigid move, fitted to the posed points Y by its weights (joints holding too little follow
    their parent) -> R, t"""
    n = len(rig["J"]); ch = children(rig["parent"]); W = rig["W"]
    R = np.tile(np.eye(3), (n, 1, 1)); t = np.zeros((n, 3))
    order = [k for k in range(n) if rig["parent"][k] < 0]
    i = 0
    while i < len(order):
        order += ch[order[i]]; i += 1
    for j in order:
        sel = W[:, j] > 0.05
        if sel.sum() < 10:
            p = rig["parent"][j]
            if p >= 0:
                R[j], t[j] = R[p], t[p]
            continue
        w = W[sel, j] / W[sel, j].sum()
        cx = (w[:, None] * REST[sel]).sum(0); cy = (w[:, None] * Y[sel]).sum(0)
        H = (w[:, None] * (REST[sel] - cx)).T @ (Y[sel] - cy)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R[j] = Vt.T @ D @ U.T; t[j] = cy - R[j] @ cx
    return R, t


def axis_turn(n, a):
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def bend(rig, R, t, j, Rb):
    """joint j and everything under it turned by Rb about j's posed position"""
    R, t = R.copy(), t.copy()
    pj = R[j] @ rig["J"][j] + t[j]
    for k in subtree(children(rig["parent"]), j):
        t[k] = Rb @ (t[k] - pj) + pj; R[k] = Rb @ R[k]
    return R, t


def leg_chains(rig):
    """per leg: the joints that move that leg and nothing else. Foot joint = the joint holding most of the weight of
    the leg region's lowest 2.5 cm; the chain climbs from it while the joint's subtree puts at least 80% of its
    weight on this leg's region or the body within 12 cm of the leg (so a shoulder inside the chest still counts)."""
    ch = children(rig["parent"]); W = rig["W"]
    h = FLOOR - REST[:, 1]
    out = []
    for p in range(4):
        reg = REGION == "leg%d" % p
        low = reg & (h < 0.025)
        foot = int(np.argmax(W[low].sum(0)))
        c = REST[reg].mean(0)
        near = reg | ((REGION == "body") & (np.linalg.norm((REST - c)[:, [0, 2]], axis=1) < 0.12))
        chain, j = [], foot
        while j >= 0:
            sub = subtree(ch, j)
            wsub = W[:, sub].sum(1)
            if wsub.sum() <= 0 or wsub[near].sum() / wsub.sum() < 0.80:
                break
            other = max(wsub[REGION == "leg%d" % q].sum() for q in range(4) if q != p)
            if other > 0.05 * wsub.sum():
                break
            chain.append(j); j = rig["parent"][j]
        out.append(chain[::-1])              # top joint first
    return out


def run(rig, name):
    res = {"name": name, "joints": len(rig["J"])}
    rig = dict(rig); rig["W"] = page_weights(rig["W"])
    W = rig["W"]; J = rig["J"]; h = FLOOR - REST[:, 1]
    ch = children(rig["parent"])
    chains = leg_chains(rig)
    headv, tailv = REGION == "head", REGION == "tail"

    # ---- P0: the skeleton
    p0 = {"legs": []}
    for p, chain in enumerate(chains):
        reg = REGION == "leg%d" % p
        junction = S["legs"][LEG_NAMES[p]]["junction_cm"] / 100
        jh = [float(FLOOR - J[j][1]) for j in chain]
        inleg = [j for j in chain if (FLOOR - J[j][1]) < junction + 0.01
                 and np.linalg.norm((J[j] - REST[reg].mean(0))[[0, 2]]) < 0.06]
        p0["legs"].append({"leg": LEG_NAMES[p], "chain": [rig["names"][j] for j in chain], "joint_heights_cm": [round(x * 100, 1) for x in jh],
                           "joints_in_the_separate_leg": len(inleg), "ok": len(chain) >= 2 and len(inleg) >= 1})
    used = set(j for c in chains for j in c)
    p0["legs_share_no_joint"] = len(used) == sum(len(c) for c in chains)
    kinds = ["head", "tail", "body"] + ["leg%d" % p for p in range(4)]
    most = [kinds[int(np.argmax([W[REGION == k, j].sum() for k in kinds]))] if W[:, j].sum() > 0 else None for j in range(len(J))]
    hj = [j for j in range(len(J)) if most[j] == "head" and j not in used]
    tj = [j for j in range(len(J)) if most[j] == "tail" and j not in used]
    trunk = [j for j in range(len(J)) if most[j] == "body" and j not in used]
    p0["head_joints"], p0["tail_joints"], p0["trunk_joints"] = len(hj), len(tj), len(trunk)
    p0["joints_without_weight"] = int(sum(m is None for m in most))
    p0["passes_rule"] = bool(all(l["ok"] for l in p0["legs"]) and p0["legs_share_no_joint"] and len(hj) >= 1 and len(tj) >= 2 and len(trunk) >= 3)
    res["P0"] = p0

    # ---- P1: bending each joint below the top of each leg chain by 36, 45, 60 degrees further, in the rest pose and the
    # recorded poses. Share of the leg's edges past log 1.3 against unbent, and the narrowest girth (mean distance from
    # the bone axis in 1 cm slices within 4 cm of the joint, slices fixed in the unbent pose) against unbent.
    starts = {"rest": transforms(rig, {})}
    for fr in RECORDED:
        starts["recorded %d" % fr] = fit(rig, v25_pose(fr))
    p1 = []
    for pname, (R0, t0) in starts.items():
        X0 = skin(R0, t0, REST, W)
        for p, chain in enumerate(chains):
            legv = W[:, chain].sum(1) > 0.5
            lege = E[legv[E[:, 0]] & legv[E[:, 1]]]
            pv = np.nonzero(legv)[0]
            reg = REGION == "leg%d" % p
            tip = REST[reg][np.argsort(-REST[reg][:, 1])[:20]].mean(0)
            for j in chain[1:]:
                par = rig["parent"][j]
                kids = [k for k in ch[j] if k in chain]
                pj = R0[j] @ J[j] + t0[j]
                up = (R0[par] @ J[par] + t0[par]) - pj
                down = (R0[j] @ (J[kids[0]] if kids else tip) + t0[j]) - pj
                up /= max(np.linalg.norm(up), 1e-9); down /= max(np.linalg.norm(down), 1e-9)
                n = np.cross(-up, down)
                if np.linalg.norm(n) > 0.05:       # already bent: further from straight
                    axes = [n / np.linalg.norm(n)]
                else:                               # straight: both ways about the body's side-to-side line
                    ax = R0[par] @ np.array([1.0, 0, 0]); axes = [ax, -ax]
                for ang in (36, 45, 60):
                    worst = {"share": 0.0, "girth": 9.0}
                    for ax in axes:
                        Rb = axis_turn(ax, np.radians(ang))
                        R1, t1 = bend(rig, R0, t0, j, Rb)
                        X1 = skin(R1, t1, REST, W)
                        if len(lege):
                            worst["share"] = max(worst["share"], float((stretch(X0, X1, lege) > LOG13).mean()))
                        for ax0, ax1 in ((down, Rb @ down), (up, up)):
                            q0 = X0[pv] - pj; s0 = q0 @ ax0; r0 = np.linalg.norm(q0 - s0[:, None] * ax0, axis=1)
                            q1 = X1[pv] - pj; s1 = q1 @ ax1; r1 = np.linalg.norm(q1 - s1[:, None] * ax1, axis=1)
                            for k in range(4):
                                m = (s0 >= k * 0.01) & (s0 < (k + 1) * 0.01)
                                if m.sum() > 5:
                                    worst["girth"] = min(worst["girth"], float(r1[m].mean() / r0[m].mean()))
                    p1.append({"pose": pname, "leg": LEG_NAMES[p], "joint": rig["names"][j], "height_cm": round(float(FLOOR - J[j][1]) * 100, 1),
                               "angle": ang, "edges_past_log1.3": round(worst["share"], 4), "girth_min_ratio": round(worst["girth"], 3),
                               "leg_points": int(legv.sum())})
    a45 = [x for x in p1 if x["angle"] == 45]
    res["P1"] = {"worst_share_45": max((x["edges_past_log1.3"] for x in a45), default=float("nan")),
                 "worst_girth_45": min((x["girth_min_ratio"] for x in a45), default=float("nan")),
                 "worst_girth_45_rest": min((x["girth_min_ratio"] for x in a45 if x["pose"] == "rest"), default=float("nan")),
                 "cases_45": len(a45), "cases_45_under_0.80": int(sum(x["girth_min_ratio"] < 0.80 for x in a45)), "detail": p1}
    res["P1"]["passes"] = bool(a45) and res["P1"]["worst_share_45"] <= 0.10 and res["P1"]["worst_girth_45"] >= 0.80

    # ---- P2: head kept apart. Every leg joint turned 60 degrees (top joints 30), body joints fixed
    Wg_full = np.zeros((len(REST_G), W.shape[1]))
    hidx = np.nonzero(headv)[0]
    Wg_full[:] = W[hidx[np.argmin(np.linalg.norm(REST_G[:, None] - REST[None, hidx], axis=2), axis=1)]]
    mv = 0.0
    for sgn in (1, -1):
        turns = {}
        for chain in chains:
            for k, j in enumerate(chain):
                turns[j] = rot_x(sgn * np.radians(30 if k == 0 else 60))
        X1 = pose(rig, turns); Xg1 = pose(rig, turns, REST_G, Wg_full)
        mv = max(mv, float(np.linalg.norm(X1[headv] - REST[headv], axis=1).max()), float(np.linalg.norm(Xg1 - REST_G, axis=1).max()))
    res["P2"] = {"head_move_max_mm": round(mv * 1000, 3), "passes": mv <= 0.001}

    # ---- P3: the chest sheet. Each leg's top joint swung 30 degrees each way. Two numbers, each against the earlier
    # re-rig's round 2 measured the same way (its sheet was plain to see): the share of nearby body edges past log 1.3
    # (body points within 12 cm of the leg and under 25 cm), and how far the body's centre line (within 1.5 cm of the
    # middle, within 10 cm of the leg along the body, under 25 cm) moves as a share of the leg's own move.
    p3 = []; pics = []
    xmid = float(np.median(REST[REGION == "body", 0]))
    for p, chain in enumerate(chains):
        if not chain:
            continue
        top = chain[0]; legm = REGION == "leg%d" % p
        c = REST[legm].mean(0)
        nearb = (REGION == "body") & (np.linalg.norm((REST - c)[:, [0, 2]], axis=1) < 0.12) & (h < 0.25)
        mid = (REGION == "body") & (np.abs(REST[:, 2] - c[2]) < 0.10) & (h < 0.25) & (np.abs(REST[:, 0] - xmid) < 0.015)
        be = E[nearb[E[:, 0]] & nearb[E[:, 1]]]
        for sgn in (1, -1):
            X1 = pose(rig, {top: rot_x(sgn * np.radians(30))})
            st = stretch(REST, X1, be)
            d = np.linalg.norm(X1 - REST, axis=1)
            p3.append({"leg": LEG_NAMES[p], "swing": 30 * sgn, "body_edges_past_log1.3": round(float((st > LOG13).mean()), 4),
                       "body_edges_past_log2": round(float((st > np.log(2)).mean()), 4),
                       "centre_line_move_share": round(float(d[mid].mean() / max(d[legm].mean(), 1e-9)), 3),
                       "leg_move_cm": round(float(d[legm].mean()) * 100, 1), "body_points": int(nearb.sum())})
            if sgn == 1:
                pics.append(cm.render(X1, F, view="side" if "+x" in LEG_NAMES[p] else "side_l", size=(420, 300)))
    res["P3"] = {"worst_body_share": max(x["body_edges_past_log1.3"] for x in p3), "worst_centre_line": max(x["centre_line_move_share"] for x in p3),
                 "least_leg_move_cm": min(x["leg_move_cm"] for x in p3), "detail": p3}
    res["P3"]["passes"] = bool(res["P3"]["worst_body_share"] < P3_SHARE and res["P3"]["worst_centre_line"] < P3_CENTRE
                               and res["P3"]["least_leg_move_cm"] >= P3_LEG_MOVE)
    if pics:
        cv2.imwrite(os.path.join(OUT, "prig_%s_swing.png" % name), np.hstack(pics))

    # ---- P4: seams (seam copies share weights, so this checks the bookkeeping)
    grp = REP != np.arange(len(REST))
    turns = {j: rot_x(np.radians(40)) for chain in chains for j in chain}
    X1 = pose(rig, turns)
    gap = float(np.linalg.norm(X1[grp] - X1[REP[grp]], axis=1).max()) if grp.any() else 0.0
    res["P4"] = {"seam_gap_max_mm": round(gap * 1000, 4), "passes": gap <= 1e-4}

    # ---- pictures: the skeleton over the mesh, three views
    row = []
    for view in ("side", "front", "top"):
        lines = [(J[rig["parent"][k]], J[k], (0, 0, 255)) for k in range(len(J)) if rig["parent"][k] >= 0]
        pts = [(J[k], (0, 255, 255) if k in used else (255, 128, 0), 4) for k in range(len(J))]
        row.append(cm.render(REST, F, view=view, size=(520, 420), lines=lines, points=pts))
    cv2.imwrite(os.path.join(OUT, "prig_%s_skeleton.png" % name), np.hstack(row))
    json.dump(res, open(os.path.join(OUT, "prig_%s.json" % name), "w"), indent=1)
    show = {k: ({a: b for a, b in v.items() if a != "detail"} if isinstance(v, dict) else v) for k, v in res.items()}
    print(json.dumps(show, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "round2":
        run(round2_rig(), "round2")
    elif a == "export":
        # the welded rest mesh for Puppeteer: y up, head at +z, metres
        V = to_puppeteer(REST[UNIQ]); lut = -np.ones(len(REST), dtype=np.int64); lut[UNIQ] = np.arange(len(UNIQ))
        Fo = lut[FW]                         # a half turn keeps handedness, so the faces keep their winding
        with open(sys.argv[2], "w") as f:
            for v in V:
                f.write("v %.6f %.6f %.6f\n" % tuple(v))
            for t in Fo:
                f.write("f %d %d %d\n" % tuple(t + 1))
        print("wrote", sys.argv[2], len(V), "points", len(Fo), "faces")
    else:
        run(read_rig(a), sys.argv[2] if len(sys.argv) > 2 else "puppeteer")

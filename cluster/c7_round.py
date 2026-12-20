"""Creator 7's cat: a round body shaped by hand on the page cat's mesh (PROTOCOL_CAT.md, "a round body shaped by
hand"). CPU only. Private.

usage: python c7_round.py measure OUT FIT_DIR [REST_NPZ]
           check R1's ruler on the side-on frames: the real outline and the model's (the page cat's rest shape, or
           REST_NPZ's, in FIT_DIR's fitted pose through its fitted cameras). Writes OUT/ruler.json and ruler.jpg
           (green: real, magenta: model; the back line, the belly line and the floor line over the middle half of
           the withers-to-tail-base span). Also head and tail size against the keypoints.
       python c7_round.py make OUT_NPZ [PAGE_BIN]
           the hand-made rest shape (amounts: SHAPE below, or env AMOUNTS='{"name": value, ...}' over them) in
           page_cat_whole.npz's layout, with its joints; PAGE_BIN: the same points as raw float32 for the local page
           preview (body points, then head piece points)
The ruler, the same on both outlines: columns of the middle half of the span between the withers and the tail base
(named points: the pose model's keypoints on the real frame, the same points of the mesh on the model). Back line and
belly line: the median top and bottom of the outline over those columns. Floor line: the 99.5th percentile of the
outline's rows (the near paws). Length L: withers to tail base in the picture.
  stands = (floor - back) / L,  clearance = (floor - belly) / (floor - back),  depth = (belly - back) / L
"""
import json
import os
import sys

import cv2
import numpy as np

SIDE = []  # left out of the public copy (set on a creator's private footage or on a shape made from it): your own  # raw frames filmed within about 25 degrees of side-on


def ruler(mask, pa, pb):
    xa, xb = sorted([float(pa[0]), float(pb[0])])
    c0, c1 = int(round(xa + 0.25 * (xb - xa))), int(round(xa + 0.75 * (xb - xa)))
    cols = mask[:, max(c0, 0):c1 + 1]
    has = cols.any(0)
    if has.sum() < 5:
        return None
    top = cols.argmax(0)[has]
    bottom = (mask.shape[0] - 1 - cols[::-1].argmax(0))[has]
    floor = float(np.percentile(np.nonzero(mask)[0], 99.5))
    back, belly = float(np.median(top)), float(np.median(bottom))
    L = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
    return {"stands": (floor - back) / L, "clearance": (floor - belly) / (floor - back), "depth": (belly - back) / L, "lines": [c0, c1, back, belly, floor]}


def measure(out, fit_dir, rest=None):
    import torch
    if rest:
        os.environ["REST"] = rest
    os.environ.setdefault("UPPER", "1")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import c7_fit as cf
    os.makedirs(out, exist_ok=True)
    tpl = cf.Template()
    z = np.load(os.path.join(fit_dir, "fit.npz"))
    raws = np.array([int(str(s).split()[-1]) for s in z["label"]])
    kz = np.load(cf.KPF)
    assert (kz["raw"] == raws).all()
    names = [str(s) for s in kz["names"]]
    kp = {n: kz["kp"][:, names.index(n)] for n in list(tpl.lm.keys())}
    free = torch.zeros(cf.NB, 1)
    free[z["free"].tolist()] = 1
    with torch.no_grad():
        Xs, Js = tpl.shaped(torch.tensor(z["logs"]))
        V = tpl.pose(Xs, Js, (torch.tensor(z["stand"])[None] + torch.tensor(z["delta"])) * free)
        uv, _ = cf.project(V, torch.tensor(z["rc"]), torch.tensor(z["tc"]), cf.FOCAL0 * float(np.exp(z["logf"][0])), tpl.t["centre"], (1920, 1080))
    uv = uv.numpy()
    rows, tiles = [], []
    for i, r in enumerate(raws):
        if r not in SIDE:
            continue
        mask = np.load(os.path.join(cf.ANNOT, "%05d.npy" % r), allow_pickle=True) > 0
        mm = cf.raster(uv[i], tpl.F, (1920, 1080), 1.0)
        a, b = kp["back_base"][i], kp["tail_base"][i]
        ma, mb = uv[i][tpl.lm["back_base"]], uv[i][tpl.lm["tail_base"]]
        real = ruler(mask, a, b) if min(a[2], b[2]) > 0.5 else None
        model = ruler(mm, ma, mb)
        rows.append({"raw": int(r), "real": real, "model": model})
        im = cv2.imread(os.path.join(cf.JPEG, "%05d.jpg" % r))
        for msk, res, col, pts in ((mask, real, (0, 255, 0), (a, b)), (mm, model, (255, 0, 255), (ma, mb))):
            cs, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, col, 2)
            if res:
                c0, c1, back, belly, floor = res["lines"]
                for y in (back, belly, floor):
                    cv2.line(im, (c0, int(y)), (c1, int(y)), col, 3)
                for p in pts:
                    cv2.circle(im, (int(p[0]), int(p[1])), 9, col, -1)
        ys, xs = np.nonzero(mask)
        c = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.6
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        M = np.array([[240 / c, 0, 240 - cx * 240 / c], [0, 240 / c, 240 - cy * 240 / c]])
        t = cv2.warpAffine(im, M, (480, 480), flags=cv2.INTER_AREA)
        cv2.putText(t, "raw %d" % r, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(out, "ruler.jpg"), np.vstack([np.hstack(tiles[k:k + 5]) for k in range(0, len(tiles), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    res = {"frames": rows}
    for who in ("real", "model"):
        for k in ("stands", "clearance", "depth"):
            v = [x[who][k] for x in rows if x[who]]
            res["%s_%s_median" % (who, k)] = float(np.median(v))
            res["%s_%s_all" % (who, k)] = [round(x, 3) for x in v]
    # head and tail size: distances between named points, real keypoints over the model's, frames where both are seen
    for name, (p, q) in {"ear tip to ear tip": ("left_earend", "right_earend"), "nose to ear tips (mean)": ("nose", "left_earend"),
                         "tail base to tail tip": ("tail_base", "tail_end"), "withers to tail base": ("back_base", "tail_base")}.items():
        ok = (kp[p][:, 2] > 0.5) & (kp[q][:, 2] > 0.5)
        dr = np.linalg.norm(kp[p][ok, :2] - kp[q][ok, :2], axis=1)
        dm = np.linalg.norm(uv[ok][:, tpl.lm[p]] - uv[ok][:, tpl.lm[q]], axis=1)
        res["real_over_model: " + name] = {"frames": int(ok.sum()), "median": float(np.median(dr / dm)) if ok.any() else None,
                                           "quartiles": np.round(np.percentile(dr / dm, [25, 75]), 3).tolist() if ok.any() else None}
    json.dump(res, open(os.path.join(out, "ruler.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "frames"}, indent=1))
    ok = {"stands": abs(res["model_stands_median"] / res["real_stands_median"] - 1) <= 0.10,
          "clearance": abs(res["model_clearance_median"] - res["real_clearance_median"]) <= 0.05,
          "depth": abs(res["model_depth_median"] / res["real_depth_median"] - 1) <= 0.10}
    print("R1:", ok, "PASS" if all(ok.values()) else "FAIL")


# the amounts used are left out of the public copy (set on a creator's private footage or on a shape made from it); these change nothing: give your own as AMOUNTS
SHAPE = {"trunk_length": 1.0, "belly_drop": 0.0, "barrel_mid": 1.0, "barrel_ends": 1.0, "head": 1.0, "tail": 1.0,
         "rump": 0.0, "shoulder": 0.0, "back_rise": 0.0}
ZA, ZB = -0.20, -0.02  # the trunk stretches evenly between these (behind the front legs to ahead of the hind legs, rest z)
ZF, ZR = -0.27, 0.07   # the trunk from the neck to the rump, for the fields that fade at its ends
HIND = list(range(12, 25))  # bones that move back with the rear of the trunk: tail and hind legs


def ss(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def make(out_npz, page_bin=None):
    os.environ.setdefault("UPPER", "1")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import c7_fit as cf
    A = dict(SHAPE)
    A.update(json.loads(os.environ.get("AMOUNTS", "{}")))
    t = cf.Template()
    X0, J0, h, tau, F = t.X.copy(), t.J.copy(), t.h, t.tau, t.F
    MID, Y0 = cf.MID, cf.Y0
    X, J = X0.copy(), J0.copy()
    # memberships by place on the body (the skin weights will not do: the belly's underside is partly weighted to the legs)
    mid = (X0[:, 2] > -0.16) & (X0[:, 2] < -0.08) & (np.abs(X0[:, 0] - MID) < 0.03) & (h < 0.01) & (tau < 0.01)
    yb = float(np.percentile(X0[mid, 1], 99.5))           # the belly's underside at mid-trunk
    leg = ss(yb, yb + 0.03, X0[:, 1])                     # 1 on the legs below the belly
    body = (1 - h) * (1 - tau) * (1 - leg)                # trunk, shoulders and haunches
    s = np.clip((X0[:, 2] - ZA) / (ZB - ZA), 0, 1)        # along the stretch: 0 behind the front legs, 1 ahead of the hind legs
    s2 = np.clip((X0[:, 2] - ZF) / (ZR - ZF), 0, 1)       # along the whole trunk
    bell = ss(0.0, 0.4, s2) * (1 - ss(0.6, 1.0, s2))
    # sizes: head about the neck ring, tail about its base
    X += h[:, None] * (A["head"] - 1) * (X0 - J0[3])
    X += tau[:, None] * (A["tail"] - 1) * (X0 - J0[13])
    J[14:17] = J0[13] + A["tail"] * (J0[14:17] - J0[13])
    # barrel: wider about the midline
    wide = A["barrel_ends"] + (A["barrel_mid"] - A["barrel_ends"]) * bell
    X[:, 0] += body * (wide - 1) * (X0[:, 0] - MID)
    # belly drop: the underside moves down, nothing at the spine line, nothing on the legs
    X[:, 1] += (1 - h) * (1 - tau) * (1 - ss(yb + 0.005, yb + 0.03, X0[:, 1])) * A["belly_drop"] * bell * ss(Y0 + 0.05, yb, X0[:, 1])
    # fuller ends, outward along the surface normal: the rump (the upper half, at and behind the hips) and the shoulder hump
    if A["rump"] or A["shoulder"] or A["back_rise"]:
        n = np.zeros_like(X0)
        fn = np.cross(X0[F[:, 1]] - X0[F[:, 0]], X0[F[:, 2]] - X0[F[:, 0]])
        for k in range(3):
            np.add.at(n, F[:, k], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        if np.dot((X0 - X0.mean(0)).ravel(), n.ravel()) < 0:
            n = -n
        up = 1 - ss(Y0 + 0.04, Y0 + 0.16, X0[:, 1])  # 1 on the upper half
        X += (body * A["rump"] * ss(0.6, 0.9, s2) * up)[:, None] * n
        X += (body * A["shoulder"] * (1 - ss(0.1, 0.4, s2)) * up)[:, None] * n
        X[:, 1] -= body * A["back_rise"] * bell * (1 - ss(Y0 - 0.01, Y0 + 0.08, X0[:, 1]))
    # trunk length: the rear moves back; the trunk stretches evenly between the front and the hind legs, which move whole
    dz = (A["trunk_length"] - 1) * float(np.linalg.norm(np.array(cf.LM["back_base"]) - np.array(cf.LM["tail_base"])))
    X[:, 2] += dz * s
    J[HIND, 2] += dz
    for b in (0, 1, 2):
        J[b, 2] += dz * np.clip((J0[b, 2] - ZA) / (ZB - ZA), 0, 1)
    # numbers
    f0 = np.cross(X0[F[:, 1]] - X0[F[:, 0]], X0[F[:, 2]] - X0[F[:, 0]])
    f1 = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    flipped = int(((f0 * f1).sum(1) < 0).sum())
    E = t.edges
    st = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) / np.maximum(np.linalg.norm(X0[E[:, 0]] - X0[E[:, 1]], axis=1), 1e-9)
    L = float(np.linalg.norm(X[t.lm["back_base"]] - X[t.lm["tail_base"]]))
    band = (s > 0.3) & (s < 0.7) & (h < 0.01) & (tau < 0.01)
    floor, back, belly = float(X[:, 1].max()), float(X[band, 1].min()), float(np.percentile(X[band & mid, 1], 99.5))
    half = float(np.percentile(np.abs(X[band, 0] - MID), 99.5))
    rep = {"amounts": A, "rear_moved_back_m": dz, "faces_turned_inside_out": flipped, "edge_stretch_median_95th_max": np.round(np.percentile(st, [50, 95, 100]), 3).tolist(),
           "at rest": {"length_m": round(L, 3), "stands": round((floor - back) / L, 3), "clearance": round((floor - belly) / (floor - back), 3),
                       "depth": round((belly - back) / L, 3), "width_over_depth_mid_trunk": round(2 * half / (belly - back), 3)},
           "box_min": np.round(X.min(0), 3).tolist(), "box_max": np.round(X.max(0), 3).tolist()}
    print(json.dumps(rep, indent=1))
    w = np.load(cf.WHOLE)
    np.savez(out_npz, X=X.astype(np.float64), F=w["F"], UV=w["UV"], n_body=w["n_body"], J=J, amounts=json.dumps(rep))
    if page_bin:
        X.astype("<f4").tofile(page_bin)
        print("page points: %d floats in %s (body %d points, then the head piece)" % (X.size, page_bin, t.nb))


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        make(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

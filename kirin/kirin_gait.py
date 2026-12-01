"""Kirin's cat walk, skeleton only (work/pets/PROTOCOL_CAT.md): checks K1 to K3.
The walking measures of cluster/gait_stats.py (real cats from video), done in 3D on Kirin's generated walks and on
version 25's 16 walks, plus planted-paw slips.
- Body axis: neck base minus tail base (Kirin: joints 5 and 24; version 25: its rest joints 2 and 12, each carried by
  its own bone), levelled; body length = its median 3D length.
- Per paw: u = its place along the axis from the body's middle, h = its height, both over body length, smoothed over
  0.17 s (5 frames at 30 a second, as gait_stats.py). Swing while u grows faster than 0.25 body lengths a second for
  0.1 s or more; stance otherwise. Strides run from one swing start to the next (0.3 to 2.5 s) with a positive stance
  speed. Swing, stance, duty, frequency, sweep, lift (swing peak over the stance median of h), and each front leg's
  swing start after the same side's hind leg's, as a share of that hind stride.
- Slips: 0.1 s windows in which the paw is in stance throughout and within 0.03 body lengths of its ground level (its
  5th percentile height), while the body moves at 0.1 body lengths a second or more; the share whose horizontal move
  is at least 0.045 body lengths (about 1.5 cm on our cat), and at least 0.025 (about 8 mm).
Version 25's paws are the mean of each paw bone's points (its dominant-bone points), skinned as the page does (linear
blend), in the room (y down). Kirin's paws are joints 9, 13 (front left, right), 19, 23 (hind left, right), y up.
usage: python kirin_gait.py KIRIN_NPZ OUT_JSON"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rerig"))
SWING_V, PLANT_H, MOVE_V = 0.25, 0.03, 0.1
SLIP = (0.045, 0.025)
REAL = {"duty": 0.75, "swing_s": 0.30, "freq_hz": 0.75, "lift_bl": 0.031, "lag": 0.16}   # cat-85 video, 77 strides
K2_RANGES = {"duty": (0.6, 0.85), "swing_s": (0.2, 0.45), "freq_hz": (0.5, 2.0), "lift_bl": (0.0, 0.08),
             "lag": (0.05, 0.35)}


def smooth(x, k):
    pad = np.r_[np.repeat(x[:1], k // 2), x, np.repeat(x[-1:], k // 2)]
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def measure(paws, neck, tail, up, fps):
    """paws (T, 4, 3): front A, front B, hind A, hind B (A and B are the two sides); neck, tail (T, 3); up unit."""
    k = max(3, int(round(5 * fps / 30)) | 1)
    min_sw = max(2, int(round(0.1 * fps)))
    a = neck - tail
    BL = float(np.median(np.linalg.norm(a, axis=1)))
    ah = a - np.outer(a @ up, up)
    ax = ah / np.maximum(np.linalg.norm(ah, axis=1, keepdims=True), 1e-9)
    mid = (neck + tail) / 2
    v = np.gradient(mid, axis=0) * fps
    vh = v - np.outer(v @ up, up)
    speed = smooth(np.linalg.norm(vh, axis=1) / BL, k)
    strides, onsets, swing_runs, slips = [], {}, {}, {s: [0, 0] for s in SLIP}
    w = max(1, int(round(0.1 * fps)))
    for p in range(4):
        u = smooth(((paws[:, p] - mid) * ax).sum(1) / BL, k)
        h = smooth((paws[:, p] @ up) / BL, k)
        du = np.gradient(u) * fps
        sw = [(s, e) for s, e in runs(du > SWING_V) if e - s >= min_sw]
        swing_runs[p] = sw
        onsets[p] = []
        for (s0, e0), (s1, _) in zip(sw[:-1], sw[1:]):
            T = (s1 - s0) / fps
            if not 0.3 <= T <= 2.5:
                continue
            vs = float(-du[e0:s1].mean())
            if vs <= 0:
                continue
            strides.append({"leg": p, "period_s": T, "swing_s": (e0 - s0) / fps, "stance_s": (s1 - e0) / fps,
                            "duty": (s1 - e0) / (s1 - s0), "speed_bl_s": vs, "sweep_bl": float(u[e0] - u[s1 - 1]),
                            "lift_bl": float(h[s0:e0].max() - np.median(h[e0:s1]))})
            onsets[p].append((s0, s1))
        # slips
        in_sw = np.zeros(len(u), bool)
        for s, e in sw:
            in_sw[s:e] = True
        hr = (paws[:, p] @ up) / BL
        planted = (~in_sw) & (hr - np.percentile(hr, 5) < PLANT_H) & (speed >= MOVE_V)
        ok = np.array([planted[t:t + w + 1].all() for t in range(len(u) - w)])
        d = paws[w:, p] - paws[:-w, p]
        dh = np.linalg.norm(d - np.outer(d @ up, up), axis=1) / BL
        for s in SLIP:
            slips[s][0] += int((ok & (dh >= s)).sum())
            slips[s][1] += int(ok.sum())
    lags = []
    for fa, hi in ((0, 2), (1, 3)):
        for hs, he in onsets[hi]:
            fs = [s for s, _ in onsets[fa] if hs <= s < he]
            if fs:
                lags.append((fs[0] - hs) / (he - hs))
    complete = [sum(1 for s, e in swing_runs[p] if s > 0 and e < len(paws)) for p in range(4)]
    return {"body_len": BL, "speed_bl_s_q50": float(np.median(speed)), "strides": strides, "lags": lags,
            "slips": slips, "complete_swings": complete}


def summary(ms):
    st = [s for m in ms for s in m["strides"]]
    lg = [x for m in ms for x in m["lags"]]
    q = lambda x: [round(float(v), 3) for v in np.percentile(x, [25, 50, 75])] if len(x) else None  # noqa: E731
    out = {"strides": len(st), "lags": len(lg)}
    for key in ("duty", "swing_s", "stance_s", "speed_bl_s", "sweep_bl", "lift_bl", "period_s"):
        out[key] = q([s[key] for s in st])
    out["freq_hz"] = q([1 / s["period_s"] for s in st])
    out["lag"] = q(lg)
    for s in SLIP:
        n, d = sum(m["slips"][s][0] for m in ms), sum(m["slips"][s][1] for m in ms)
        out["slip_%.3f" % s] = {"share": n / d if d else None, "windows": d}
    return out


def paw_sets(X, e):
    """copy of cluster/feet_check.py paw_sets: each paw's 20 lowest vertices, -x front, +x front, -x hind, +x hind
    (y down, z towards the tail)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(X)
    for pct in (90, 88, 85, 82, 78, 74):
        low = X[:, 1] > np.percentile(X[:, 1], pct)
        ee = e[low[e[:, 0]] & low[e[:, 1]]]
        _, lab = connected_components(coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(n, n)), directed=False)
        labs, cnt = np.unique(lab[low], return_counts=True)
        sets = []
        for c in labs[np.argsort(-cnt)]:
            v = np.where((lab == c) & low)[0]
            if len(v) < 20:
                break
            s = v[np.argsort(-X[v, 1])[:20]]
            if all(np.linalg.norm(X[s].mean(0) - X[u].mean(0)) > 0.04 for u in sets):
                sets.append(s)
        if len(sets) >= 4:
            sets = sorted(sets[:4], key=lambda s: X[s, 2].mean())
            assert X[sets[2], 2].mean() - X[sets[1], 2].mean() >= 0.05, "front and hind paws not clearly apart"
            return sorted(sets[:2], key=lambda s: X[s, 0].mean()) + sorted(sets[2:], key=lambda s: X[s, 0].mean())
    raise AssertionError("no clear four paws")


def kirin(npz):
    z = np.load(npz)
    J, fps = z["joints"].astype(np.float64), float(z["fps"])
    ms = []
    for i in range(len(J)):
        m = measure(J[i][:, [9, 13, 19, 23]], J[i][:, 5], J[i][:, 24], np.array([0, 1.0, 0]), fps)
        m["prompt"], m["seed"] = int(z["prompt_idx"][i]), int(z["seed"][i])
        ms.append(m)
    return ms, [str(p) for p in z["prompts"]]


def v25():
    import common as cm
    import rig
    D = rig.dense()
    Jr = np.array(json.load(open(os.path.join(cm.DATA, "gait.json")))["rest_joints"], dtype=np.float64)
    # the page's own paw landmarks (cluster/feet_check.py paw_sets): each paw's 20 lowest points, -x front, +x front,
    # -x hind, +x hind. (A dry run first took each paw bone's dominant points: 524 to 1,566 points, much of the leg and
    # belly; changed before Kirin's results were in.)
    F = cm.cat()["faces"].astype(np.int64)
    e = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    sets = paw_sets(rig.REST, e)
    print("version 25 paw points per paw:", [len(s) for s in sets], flush=True)
    ms = []
    for wi in range(len(D["n"])):
        st = D["start"][wi] + np.arange(D["n"][wi] * 3)
        T = D["bones"][st].astype(np.float64)
        H, root, dy = D["H"][st].astype(np.float64), D["root"][st].astype(np.float64), D["dy"][st].astype(np.float64)

        def world(X):
            return np.einsum("sij,svj->svi", H, X) + root[:, None] + np.c_[np.zeros(len(st)), dy, np.zeros(len(st))][:, None]
        paws = np.stack([world(rig.lbs(T, rig.REST[s], rig.OLD_IDX[s], rig.OLD_W[s])).mean(1) for s in sets], 1)
        jt = lambda k: np.einsum("sij,j->si", T[:, k, :, :3], Jr[k]) + T[:, k, :, 3]  # noqa: E731
        neck, tail = world(jt(2)[:, None])[:, 0], world(jt(12)[:, None])[:, 0]
        m = measure(paws, neck, tail, np.array([0, -1.0, 0]), 30.0)
        m["walk"] = int(wi)
        ms.append(m)
    return ms


if __name__ == "__main__":
    npz, out = sys.argv[1:3]
    vm = v25()
    if npz == "-":   # version 25 alone (a dry run of the measures before Kirin's walks exist)
        V = summary(vm)
        json.dump({"v25_summary": V, "v25_body_len_m": round(float(np.median([m["body_len"] for m in vm])), 4)},
                  open(out, "w"), indent=1)
        print("v25:", json.dumps(V), "body length", np.median([m["body_len"] for m in vm]))
        sys.exit(0)
    km, prompts = kirin(npz)
    walking = [m for m in km if 0.1 <= m["speed_bl_s_q50"] <= 1.0 and all(c >= 1 for c in m["complete_swings"])]
    K = summary(walking)
    V = summary(vm)
    k2 = {key: (K[key][1] if K[key] else None) for key in K2_RANGES}
    k2_in = {key: bool(val is not None and K2_RANGES[key][0] <= val <= K2_RANGES[key][1]) for key, val in k2.items()}
    res = {
        "prompts": prompts,
        "K1": {"walking_samples": len(walking), "of": len(km), "passes": len(walking) >= 21,
               "per_sample": [{"prompt": m["prompt"], "seed": m["seed"], "speed_bl_s": round(m["speed_bl_s_q50"], 3),
                               "complete_swings": m["complete_swings"], "body_len": round(m["body_len"], 4)} for m in km]},
        "K2": {"medians": k2, "in_range": k2_in, "passes": sum(k2_in.values()) >= 4, "ranges": K2_RANGES,
               "real_cats": REAL},
        "K3": {"kirin_slip_share": K["slip_0.045"]["share"], "v25_slip_share": V["slip_0.045"]["share"],
               "passes": bool(K["slip_0.045"]["share"] is not None and V["slip_0.045"]["share"] is not None
                              and K["slip_0.045"]["share"] <= V["slip_0.045"]["share"])},
        "kirin_summary": K, "v25_summary": V,
        "v25_body_len_m": round(float(np.median([m["body_len"] for m in vm])), 4),
    }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("K1", "K2", "K3")}, indent=1, default=str)[:4000])
    print("kirin:", json.dumps(K))
    print("v25:  ", json.dumps(V))

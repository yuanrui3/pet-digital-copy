"""Gait scorer check (work/pets/PROTOCOL_CAT.md, "Gait scorer: do slips stay in view when the body's travel changes?").
kirin_gait.measure counts a slip only in planted-paw windows where the body moves at MOVE_V or more. Here the whole
cat of each saved version 25 walk is shifted (a constant offset; a backward drift along its own body axis) and the
slips are counted twice: as scored now (gate on the shifted walk), and with the unshifted walk's windows kept.
The scorer is not edited: its slip part is repeated here and must first give measure's own counts.
usage: python slip_shift_check.py OUT_JSON"""
import json
import sys

import numpy as np

import kirin_gait as kg

RATES = (0.1, 0.25, 0.5, 0.75, 1.0)      # backward drift, body lengths a second; 0.5 is the note's
CONST = np.array([0.37, 0.0, 0.52])     # metres, horizontal (y is the room's up-down)
TRAVEL = (0.5, 0.85, 1.0)                # added after the result: share of the body's own travel taken away
KEEP = 0.95


def parts(paws, neck, tail, up, fps):
    """the slip part of kirin_gait.measure, with its pieces returned.
    -> ok (4, T-w): windows as scored; down (4, T-w): the same without the body speed gate; dh (4, T-w): the paw's
    horizontal move over the window in body lengths; speed (T,), body length, levelled axis (T, 3)"""
    k = max(3, int(round(5 * fps / 30)) | 1)
    min_sw = max(2, int(round(0.1 * fps)))
    a = neck - tail
    BL = float(np.median(np.linalg.norm(a, axis=1)))
    ah = a - np.outer(a @ up, up)
    ax = ah / np.maximum(np.linalg.norm(ah, axis=1, keepdims=True), 1e-9)
    mid = (neck + tail) / 2
    v = np.gradient(mid, axis=0) * fps
    vh = v - np.outer(v @ up, up)
    speed = kg.smooth(np.linalg.norm(vh, axis=1) / BL, k)
    w = max(1, int(round(0.1 * fps)))
    ok, down, dh = [], [], []
    for p in range(4):
        u = kg.smooth(((paws[:, p] - mid) * ax).sum(1) / BL, k)
        du = np.gradient(u) * fps
        in_sw = np.zeros(len(u), bool)
        for s, e in [(s, e) for s, e in kg.runs(du > kg.SWING_V) if e - s >= min_sw]:
            in_sw[s:e] = True
        hr = (paws[:, p] @ up) / BL
        dn = (~in_sw) & (hr - np.percentile(hr, 5) < kg.PLANT_H)
        pl = dn & (speed >= kg.MOVE_V)
        ok.append(np.array([pl[t:t + w + 1].all() for t in range(len(u) - w)]))
        down.append(np.array([dn[t:t + w + 1].all() for t in range(len(u) - w)]))
        d = paws[w:, p] - paws[:-w, p]
        dh.append(np.linalg.norm(d - np.outer(d @ up, up), axis=1) / BL)
    return np.array(ok), np.array(down), np.array(dh), speed, BL, ax


def shifted(walk, off):
    paws, neck, tail, up, fps = walk
    return paws + off[:, None], neck + off, tail + off, up, fps


def count(walks, offs, base):
    """offs: per walk (T, 3) offset; base: per walk the unshifted parts -> counts over all walks"""
    out = {"windows_now": 0, "windows_kept": 0, "windows_both": 0, "windows_no_gate": 0, "speed_q50": []}
    for s in kg.SLIP:
        out["%.3f" % s] = {"slips_now": 0, "slips_kept": 0, "slips_kept_still_scored": 0, "slips_no_gate": 0}
    for walk, off, (ok0, down0, _, _, _, _) in zip(walks, offs, base):
        ok, down, dh, speed, _, _ = parts(*shifted(walk, off))
        out["down_changed"] = out.get("down_changed", 0) + int((down != down0).sum())   # should stay 0
        out["windows_now"] += int(ok.sum()); out["windows_kept"] += int(ok0.sum())
        out["windows_both"] += int((ok & ok0).sum()); out["windows_no_gate"] += int(down.sum())
        out["speed_q50"].append(float(np.median(speed)))
        for s in kg.SLIP:
            o = out["%.3f" % s]
            o["slips_now"] += int((ok & (dh >= s)).sum()); o["slips_kept"] += int((ok0 & (dh >= s)).sum())
            o["slips_kept_still_scored"] += int((ok0 & ok & (dh >= s)).sum())
            o["slips_no_gate"] += int((down & (dh >= s)).sum())
    out["speed_q50"] = round(float(np.median(out["speed_q50"])), 3)
    for s in kg.SLIP:
        o = out["%.3f" % s]
        o["share_now"] = o["slips_now"] / out["windows_now"] if out["windows_now"] else None
        o["share_kept"] = o["slips_kept"] / out["windows_kept"] if out["windows_kept"] else None
        o["share_no_gate"] = o["slips_no_gate"] / out["windows_no_gate"] if out["windows_no_gate"] else None
    return out


def main():
    out_json = sys.argv[1]
    walks, orig = [], kg.measure

    def spy(paws, neck, tail, up, fps):          # the walks exactly as v25() hands them to measure
        walks.append((paws.copy(), neck.copy(), tail.copy(), up.copy(), float(fps)))
        return orig(paws, neck, tail, up, fps)
    kg.measure = spy
    ms = kg.v25()
    kg.measure = orig
    base = [parts(*wk) for wk in walks]
    for wi, (m, (ok, _, dh, _, _, _)) in enumerate(zip(ms, base)):      # the repeat must be the scorer's own count
        for s in kg.SLIP:
            got = [int((ok & (dh >= s)).sum()), int(ok.sum())]
            assert got == list(m["slips"][s]), "walk %d: repeat %s, scorer %s" % (wi, got, m["slips"][s])
    print("repeat of the slip part gives the scorer's counts on all %d walks" % len(walks), flush=True)

    res = {"walks": len(walks), "frames": int(sum(len(wk[0]) for wk in walks)),
           "body_len_m": round(float(np.median([b[4] for b in base])), 4),
           "slip_thresholds_bl": list(kg.SLIP), "move_v_bl_s": kg.MOVE_V, "shifts": {}}
    zero = [np.zeros((len(wk[0]), 3)) for wk in walks]
    res["shifts"]["none"] = count(walks, zero, base)
    res["shifts"]["constant"] = count(walks, [z + CONST for z in zero], base)
    for r in RATES:
        offs = []
        for wk, b in zip(walks, base):
            BL, ax, fps = b[4], b[5], wk[4]
            offs.append(-r * BL * np.cumsum(ax, axis=0) / fps)
        res["shifts"]["drift_%.2f" % r] = count(walks, offs, base)
    for a in TRAVEL:                         # the cat covers (1 - a) of its ground with the same leg cycle; 1 = in place
        offs = []
        for paws, neck, tail, up, fps in walks:
            mid = (neck + tail) / 2
            mh = mid - np.outer(mid @ up, up)
            offs.append(-a * (mh - mh[:1]))
        res["shifts"]["travel_-%d%%" % round(100 * a)] = count(walks, offs, base)
    n, c = res["shifts"]["none"], res["shifts"]["constant"]
    res["constant_unchanged"] = bool(all(n[k] == c[k] for k in ("windows_now", "windows_kept", "windows_no_gate"))
                                     and all(n["%.3f" % s]["slips_now"] == c["%.3f" % s]["slips_now"] for s in kg.SLIP))
    d = res["shifts"]["drift_0.50"]
    k = d["%.3f" % kg.SLIP[0]]
    cover = d["windows_both"] / d["windows_kept"] if d["windows_kept"] else None
    caught = k["slips_kept_still_scored"] / k["slips_kept"] if k["slips_kept"] else None
    res["rule"] = {"coverage_kept": cover, "slips_caught": caught, "limit": KEEP,
                   "scorer_enough_as_it_is": bool(cover is not None and caught is not None and cover >= KEEP
                                                  and caught >= KEEP)}
    json.dump(res, open(out_json, "w"), indent=1)
    print("%-11s %9s %9s %9s %8s | slips at %.3f: %8s %8s %8s %8s" % (
        "shift", "now", "kept", "both", "no gate", kg.SLIP[0], "now", "kept", "caught", "no gate"))
    for name, s in res["shifts"].items():
        o = s["%.3f" % kg.SLIP[0]]
        print("%-11s %9d %9d %9d %8d |                 %8d %8d %8d %8d   body speed %.3f" % (
            name, s["windows_now"], s["windows_kept"], s["windows_both"], s["windows_no_gate"], o["slips_now"],
            o["slips_kept"], o["slips_kept_still_scored"], o["slips_no_gate"], s["speed_q50"]))
    print(json.dumps({"constant_unchanged": res["constant_unchanged"], "rule": res["rule"]}, indent=1))


if __name__ == "__main__":
    main()

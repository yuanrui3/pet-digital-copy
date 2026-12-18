"""Verdict of step A of the held-shape start (work/pets/PROTOCOL_CAT.md, "Held-shape start"), from prior_rounds.py's
rounds.json. CPU only.
  Hold works: files 001 to HOLD (the body held still) all have 3 or more legs.
  Step A: median leg count of files HOLD+RAMP+1 to LAST (body free at full rate) is 3 or more.
usage: python -I hold_verdict.py ROUNDS_JSON OUT_JSON HOLD RAMP LAST
"""
import json
import statistics
import sys


def main():
    src, out = sys.argv[1:3]
    hold, ramp, last = (int(x) for x in sys.argv[3:6])
    legs = {int(k): v["legs"] for k, v in json.load(open(src)).items()}
    held = [legs[r] for r in range(1, hold + 1) if r in legs]
    free = [legs[r] for r in range(hold + ramp + 1, last + 1) if r in legs]
    res = dict(start=legs.get(0), held=held, ramp=[legs.get(r) for r in range(hold + 1, hold + ramp + 1)], free=free)
    res["hold_works"] = "PASS" if len(held) == hold and min(held) >= 3 else "FAIL"
    res["free_median"] = float(statistics.median(free)) if free else None
    res["step_A"] = "PASS" if (res["hold_works"] == "PASS" and len(free) == last - hold - ramp
                               and res["free_median"] >= 3) else "FAIL"
    json.dump(res, open(out, "w"), indent=1)
    print("start %s | held %s (%s) | ramp %s | free %s median %s | STEP A %s" % (
        res["start"], held, res["hold_works"], res["ramp"], free, res["free_median"], res["step_A"]))


if __name__ == "__main__":
    main()

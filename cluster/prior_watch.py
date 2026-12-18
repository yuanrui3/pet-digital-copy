"""Stop rules of the shape-prior run (work/pets/PROTOCOL_CAT.md, "Shape-prior run from the Body tab cat").
Watches a training run's saved rest shapes (NNN-fg-proxy.obj, written at the start of round NNN) and stops the
training process when a rule trips:
  start   file 000 (the loaded prior, before any fitting): fewer than 3 legs -> stop (the prior did not come through)
  r30/r40 files 029 and 039 (as "rounds 30 and 40" in mesh_check.py): 2 or fewer legs at both -> stop
Leg count as in mesh_check.py. Writes RUN_DIR/prior_watch.json. Exit 0 = run goes on (or training ended by
itself), 10 = stopped by a rule.
usage: python -I prior_watch.py RUN_DIR TRAIN_PID
"""
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mesh_check import body, legs

SETTLE, POLL = 20, 30  # a file counts once unchanged for SETTLE s


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def count(path):
    m, others = body(path)
    n, slabs = legs(m)
    return dict(legs=n, slabs=slabs, other_pieces=others[:3])


def wait_for(path, pid):
    while True:
        if os.path.exists(path) and time.time() - os.path.getmtime(path) > SETTLE:
            return True
        if not alive(pid):
            return os.path.exists(path)
        time.sleep(POLL)


def main():
    run, pid = sys.argv[1], int(sys.argv[2])
    log = {"rules": "start: 000 >= 3 legs; stop if 029 and 039 both <= 2"}
    out = os.path.join(run, "prior_watch.json")

    def stop(reason):
        log["verdict"] = "STOPPED: " + reason
        json.dump(log, open(out, "w"), indent=1)
        print("prior_watch:", log["verdict"], flush=True)
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
        sys.exit(10)

    for name, f in (("start", "000"), ("r30", "029"), ("r40", "039")):
        path = os.path.join(run, "%s-fg-proxy.obj" % f)
        if not wait_for(path, pid):
            log["verdict"] = "training ended before file %s" % f
            json.dump(log, open(out, "w"), indent=1)
            print("prior_watch:", log["verdict"], flush=True)
            return 0
        log[name] = count(path)
        print("prior_watch: %s legs %d %s" % (name, log[name]["legs"], log[name]["slabs"]), flush=True)
        json.dump(log, open(out, "w"), indent=1)
        if name == "start" and log[name]["legs"] < 3:
            stop("start shape has %d legs" % log[name]["legs"])
        if name == "r40" and log["r30"]["legs"] <= 2 and log["r40"]["legs"] <= 2:
            stop("legs %d at round 30 and %d at round 40" % (log["r30"]["legs"], log["r40"]["legs"]))
    log["verdict"] = "goes on to the end"
    json.dump(log, open(out, "w"), indent=1)
    print("prior_watch:", log["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

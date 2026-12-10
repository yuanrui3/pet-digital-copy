"""Prepares one clip for Lab4D in the order of its own scripts/run_preprocess.py, calling the same functions.
That script cannot be used as it is: it imports Track-Anything's screen program at the top, and the outlines here
come from SAM 2 (prep_outline.py) instead. Run from the Lab4D folder, in env-prep:
  python -I prep_clip.py filter  SEQ        kept frames (JPEGImages) picked from the raw frames (JPEGImagesRaw) by
                                            Lab4D's motion filter; prints FILTER kept=.. raw=.. last=.. capped=..
  python -I prep_clip.py priors  SEQ VID    flow at 1, 2, 4, 8 frames apart, depth, crops, cameras, config, features
  python -I prep_clip.py cameras SEQ [SEQ ...]
                                            how far round the cat the first-guess cameras go (check V1); numpy only.
                                            With several parts, over all of them together (each part's cameras are
                                            set against the same canonical cat by Lab4D's canonical registration)
  python -I prep_clip.py drop    SEQ FIRST LAST
                                            removes the kept frames with raw ids FIRST..LAST (a hand over the cat)
                                            and their outlines; only between stage a and stage b
  python -I prep_clip.py combine VID SEQ [SEQ ...]
                                            writes database/configs/VID.config listing the prepared parts in that
                                            order (video 0 first), so Lab4D trains one cat on all of them
SEQ is a creator's clip, cat-cNN-0000 (anything else is refused, so the reference cats cannot be overwritten);
VID is the name before the last number, cat-cNN.
"""
import glob
import os
import re
import shutil
import sys
import time

import numpy as np

OUT = "database/processed/"
MIN_KEPT = 60       # V0: frames the motion filter must keep
MIN_SPAN = 90.0     # V1: degrees the first-guess cameras must span round the cat
CAP = 500           # Lab4D's own limit on kept frames


def lab4d_light():
    """Lab4D's package top imports its whole training side, and with it modules env-prep does not have (pysdf),
    only to attach profiling labels to them. The preparation code needs a few of its utility files, so the top is
    replaced by an empty stand-in that points at the same folder; the files themselves are Lab4D's, unchanged."""
    import types
    pkg = types.ModuleType("lab4d")
    pkg.__path__ = [os.path.join(os.getcwd(), "lab4d")]
    sys.modules["lab4d"] = pkg


def check_name(seq):
    if not re.fullmatch(r"cat-c\d\d-\d{4}", seq):
        sys.exit("refused: %s is not a creator's clip name (cat-cNN-0000)" % seq)


def run_filter(seq):
    from preprocess.third_party.vcnplus.frame_filter import frame_filter
    raw = sorted(glob.glob("%sJPEGImagesRaw/Full-Resolution/%s/*.jpg" % (OUT, seq)))
    assert len(raw) > 8, "no raw frames for %s" % seq
    for sub in ("JPEGImages", "Annotations", "Cameras", "Features", "Depth"):
        shutil.rmtree("%s%s/Full-Resolution/%s" % (OUT, sub, seq), ignore_errors=True)
    for p in glob.glob("%sFlow*/Full-Resolution/%s" % (OUT, seq)):
        shutil.rmtree(p, ignore_errors=True)
    frame_filter(seq, OUT)
    kept = sorted(glob.glob("%sJPEGImages/Full-Resolution/%s/*.jpg" % (OUT, seq)))
    last = int(os.path.basename(kept[-1])[:-4]) if kept else -1
    # the filter stops at its limit: if that happens well before the last raw frame, the end of the part is lost
    capped = len(kept) >= CAP and last < len(raw) - 30
    print("FILTER kept=%d raw=%d last=%d capped=%s" % (len(kept), len(raw), last, "yes" if capped else "no"))
    print("V0 frames: the motion filter keeps %d of %d (rule: at least %d) -> %s" % (
        len(kept), len(raw), MIN_KEPT, "meets it" if len(kept) >= MIN_KEPT else "FAILS"))
    return 0 if len(kept) >= MIN_KEPT else 10


def run_priors(seq, vid):
    from preprocess.third_party.vcnplus.compute_flow import compute_flow
    from preprocess.scripts.depth import extract_depth
    from preprocess.scripts.crop import extract_crop
    from preprocess.scripts.camera_registration import camera_registration
    from preprocess.scripts.tsdf_fusion import tsdf_fusion
    from preprocess.scripts.canonical_registration import canonical_registration
    from preprocess.scripts.write_config import write_config
    import preprocess.scripts.extract_dinov2 as dino
    # Lab4D spreads the feature step over GPUs in new processes and swallows their errors; with one GPU it is run
    # here in this process instead, so an error stops the job
    dino.gpu_map = lambda func, args, gpus=None, method="static": [func(*a) for a in args]
    t0 = time.time()

    def done(what):
        print("== %s done, %.0f s since the start" % (what, time.time() - t0), flush=True)

    n = len(glob.glob("%sJPEGImages/Full-Resolution/%s/*.jpg" % (OUT, seq)))
    m = len(glob.glob("%sAnnotations/Full-Resolution/%s/[0-9]*.npy" % (OUT, seq)))
    assert n > 8 and n == m, "%d kept frames but %d outlines" % (n, m)
    for dframe in (1, 2, 4, 8):
        compute_flow(seq, OUT, dframe)
    done("flow")
    extract_depth(seq)
    done("depth")
    extract_crop(seq, 256, 0)
    extract_crop(seq, 256, 1)
    done("crops")
    camera_registration(seq, 0)
    camera_registration(seq, 1)
    tsdf_fusion(seq, 0)
    canonical_registration(seq, 256, "quad")
    done("cameras")
    write_config(vid)
    dino.extract_dinov2(vid, 256, gpulist=[0])
    done("features")
    want = ["JPEGImages/Full-Resolution/%s/crop-256.npy", "JPEGImages/Full-Resolution/%s/full-256.npy",
            "Annotations/Full-Resolution/%s/crop-256.npy", "Annotations/Full-Resolution/%s/full-256.npy",
            "Depth/Full-Resolution/%s/crop-256.npy", "Depth/Full-Resolution/%s/full-256.npy",
            "Cameras/Full-Resolution/%s/00.npy", "Cameras/Full-Resolution/%s/01.npy",
            "Cameras/Full-Resolution/%s/01-canonical.npy",
            "Features/Full-Resolution/%s/crop-256-cse-01.npy", "Features/Full-Resolution/%s/full-256-cse-01.npy",
            "Features/Full-Resolution/%s/crop-256-dinov2-01.npy", "Features/Full-Resolution/%s/full-256-dinov2-01.npy"]
    want += ["Flow%s_%d/Full-Resolution/%%s/%s-256.npy" % (d, k, p) for d in ("FW", "BW") for k in (1, 2, 4, 8)
             for p in ("crop", "full")]
    missing = [w % seq for w in want if not os.path.exists(OUT + w % seq)]
    if not os.path.exists("database/configs/%s.config" % vid):
        missing.append("database/configs/%s.config" % vid)
    if missing:
        print("PRIORS_MISSING " + " ".join(missing))
        return 20
    print("PRIORS_COMPLETE %d frames" % n)
    return 0


def directions(seq):
    """the direction each kept frame sees the cat from, in the cat's own frame, after a 5-frame running median
    (so one wrong guess does not make the span)"""
    c = np.load("%sCameras/Full-Resolution/%s/01-canonical.npy" % (OUT, seq)).astype(np.float64)
    R, t = c[:, :3, :3], c[:, :3, 3]
    centre = -np.einsum("nji,nj->ni", R, t)                 # where the camera is, seen from the cat: -R^T t
    d = centre / np.linalg.norm(centre, axis=1, keepdims=True)
    pad = np.pad(d, ((2, 2), (0, 0)), mode="edge")
    sm = np.stack([np.median(pad[i:i + 5], axis=0) for i in range(len(d))])
    return sm / np.linalg.norm(sm, axis=1, keepdims=True)


def span(seqs):
    """the largest angle between the directions any two kept frames see the cat from, over all the parts given
    (each part smoothed on its own, so the median never runs across two parts)"""
    sm = np.concatenate([directions(s) for s in seqs])
    return float(np.degrees(np.arccos(np.clip((sm @ sm.T).min(), -1.0, 1.0)))), len(sm), sm


def sectors(sm, k=8):
    """how many kept frames see the cat from each of k equal sectors of the circle the camera travels on.
    The circle's plane is the one the viewing directions lie closest to (no axis of the cat is assumed)."""
    w, v = np.linalg.eigh(sm.T @ sm)                        # v[:, 0]: the direction the views vary least along
    az = np.degrees(np.arctan2(sm @ v[:, 1], sm @ v[:, 2])) % 360.0
    off = float(np.degrees(np.arcsin(np.clip(np.abs(sm @ v[:, 0]), 0, 1))).max())
    return np.bincount((az // (360.0 / k)).astype(int) % k, minlength=k), off


def run_cameras(seqs):
    s, n, sm = span(seqs)
    print("V1 cameras: over %d kept frames%s the first-guess cameras span %.0f degrees round the cat "
          "(rule: at least %.0f) -> %s" % (n, " of %d parts" % len(seqs) if len(seqs) > 1 else "", s, MIN_SPAN,
                                           "meets it" if s >= MIN_SPAN else "FAILS"))
    cnt, off = sectors(sm)
    print("coverage (reported, no rule): frames per 45-degree sector round the cat %s; sectors with 5 or more "
          "frames: %d of 8; the views leave that circle by at most %.0f degrees"
          % (cnt.tolist(), int((cnt >= 5).sum()), off))
    return 0 if s >= MIN_SPAN else 13


def run_drop(seq, first, last):
    """removes kept frames (and their outlines) whose raw ids are first..last; refused once stage b has run,
    since flow, crops and cameras would then be stale"""
    if os.path.exists("%sJPEGImages/Full-Resolution/%s/crop-256.npy" % (OUT, seq)):
        sys.exit("refused: stage b has already run on %s" % seq)
    gone = 0
    for f in sorted(glob.glob("%sJPEGImages/Full-Resolution/%s/[0-9]*.jpg" % (OUT, seq))):
        i = int(os.path.basename(f)[:-4])
        if first <= i <= last:
            os.remove(f)
            ann = "%sAnnotations/Full-Resolution/%s/%05d.npy" % (OUT, seq, i)
            if os.path.exists(ann):
                os.remove(ann)
            gone += 1
    n = len(glob.glob("%sJPEGImages/Full-Resolution/%s/[0-9]*.jpg" % (OUT, seq)))
    m = len(glob.glob("%sAnnotations/Full-Resolution/%s/[0-9]*.npy" % (OUT, seq)))
    print("DROP %s: removed %d kept frames with raw ids %d..%d; %d kept frames and %d outlines left"
          % (seq, gone, first, last, n, m))
    return 0 if n == m and n > 8 else 21


def run_combine(vid, seqs):
    """one Lab4D config for several prepared parts: each part's own section, renumbered in the order given"""
    import configparser
    out = configparser.ConfigParser()
    out["data"] = {"init_frame": "0", "end_frame": "-1"}
    for k, seq in enumerate(seqs):
        one = configparser.ConfigParser()
        one.read("database/configs/%s.config" % seq.rsplit("-", 1)[0])
        sec = dict(one["data_0"])
        assert sec["img_path"].rstrip("/").endswith(seq), "%s's config does not point at it" % seq
        out["data_%d" % k] = sec
    tmp = "database/configs/%s.config.tmp%d" % (vid, os.getpid())
    with open(tmp, "w") as f:
        out.write(f)
    os.replace(tmp, "database/configs/%s.config" % vid)   # in one step, so a job reading it never sees half a file
    print("COMBINED %s: %s" % (vid, ", ".join("video %d = %s" % (k, s) for k, s in enumerate(seqs))))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())     # -I leaves the working folder off the path; Lab4D is imported from it
    step, seq = sys.argv[1], sys.argv[2]
    assert os.path.isdir("database") and os.path.isdir("preprocess"), "run from the Lab4D folder"
    if step == "cameras":
        sys.exit(run_cameras(sys.argv[2:]))
    if step == "combine":
        if not re.fullmatch(r"cat-c\d\d", seq):
            sys.exit("refused: %s is not a creator's copy name (cat-cNN)" % seq)
        for s in sys.argv[3:]:
            check_name(s)
        sys.exit(run_combine(seq, sys.argv[3:]))
    check_name(seq)
    if step == "drop":
        sys.exit(run_drop(seq, int(sys.argv[3]), int(sys.argv[4])))
    lab4d_light()
    if step == "filter":
        sys.exit(run_filter(seq))
    if step == "priors":
        sys.exit(run_priors(seq, sys.argv[3]))
    sys.exit("unknown step %s" % step)

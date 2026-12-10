"""Outlines of one cat through a clip's kept frames, by SAM 2 from one box on the first kept frame (PROTOCOL_CAT.md,
the creators' pilot: SAM 2 stands in for Lab4D's Track-Anything). Writes the outline files Lab4D reads, the numbers
for checks V0 (the cat's size in the frame) and V1 (how steady the outline is), and a sheet of 16 frames to look at.
usage, in env-judge on a GPU:
  python -I prep_outline.py SAM2_CKPT FRAMES_DIR ANNOT_DIR CHECK_DIR x0,y0,x1,y1
    FRAMES_DIR  database/processed/JPEGImages/Full-Resolution/SEQ   (the kept frames, NNNNN.jpg)
    ANNOT_DIR   database/processed/Annotations/Full-Resolution/SEQ  (written: one NNNNN.npy per frame, int8, the
                frame's size; 127 = the cat, 0 = not the cat, and -1 everywhere when the cat was not found, which
                is how Lab4D's own files mark it)
    CHECK_DIR   gets outline_sheet.jpg and outline_report.json
    the box is in pixels of the full frame
Exit code: 0 = both number rules met, 11 = the cat is too small (V0), 12 = the outline is not steady (V1).
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

MIN_SIDE = 200      # V0: the box's longer side in the median kept frame, pixels
MAX_JUMP = 2.0      # V1: an outline's area may change by this factor between consecutive kept frames ...
MAX_JUMP_SHARE = 0.05   # ... in at most this share of the pairs


def clean(m):
    """the largest connected piece, and any other piece at least a tenth of its size"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= 0.1 * areas.max()]
    return np.isin(lab, keep)


def main():
    ckpt, fdir, adir, cdir, box = sys.argv[1:6]
    box = np.array([float(v) for v in box.split(",")], np.float32)
    assert box.shape == (4,) and box[2] > box[0] and box[3] > box[1], "box must be x0,y0,x1,y1"
    names = sorted((p for p in os.listdir(fdir) if p.endswith(".jpg")), key=lambda p: int(p[:-4]))
    assert len(names) > 8, "too few frames in %s" % fdir
    os.makedirs(adir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)

    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml", ckpt, device="cuda")
    area, side, masks_small = {}, {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=fdir, offload_video_to_cpu=True, offload_state_to_cpu=True)
        pred.add_new_points_or_box(inference_state=st, frame_idx=0, obj_id=1, box=box)
        for fi, _, logits in pred.propagate_in_video(st):
            m = clean((logits[0, 0] > 0).cpu().numpy())
            h, w = m.shape
            found = m.sum() >= 0.0005 * h * w
            out = np.where(m, 127, 0).astype(np.int8) if found else np.full((h, w), -1, np.int8)
            np.save(os.path.join(adir, names[fi][:-4] + ".npy"), out)
            if found:
                ys, xs = np.where(m)
                area[fi] = int(m.sum())
                side[fi] = int(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
            else:
                area[fi], side[fi] = 0, 0
            masks_small[fi] = cv2.resize(m.astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST)
    n = len(names)
    assert len(area) == n, "outlines for %d of %d frames" % (len(area), n)

    a = np.array([area[i] for i in range(n)], float)
    jump = np.array([np.inf if min(a[i], a[i + 1]) == 0 else max(a[i], a[i + 1]) / min(a[i], a[i + 1])
                     for i in range(n - 1)])
    share = float((jump > MAX_JUMP).mean())
    med_side = float(np.median([side[i] for i in range(n)]))
    not_found = int((a == 0).sum())

    pick = sorted(set(int(round(v)) for v in np.linspace(0, n - 1, 16)))
    sheet = np.zeros((4 * 270, 4 * 480, 3), np.uint8)
    for k, fi in enumerate(pick):
        im = cv2.resize(cv2.imread(os.path.join(fdir, names[fi])), (480, 270), interpolation=cv2.INTER_AREA)
        m = masks_small[fi]
        im[m > 0] = (0.65 * im[m > 0] + 0.35 * np.array([60, 220, 60])).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (0, 0, 255), 2)
        cv2.putText(im, "%s  #%d of %d" % (names[fi][:-4], fi, n), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        sheet[(k // 4) * 270:(k // 4 + 1) * 270, (k % 4) * 480:(k % 4 + 1) * 480] = im
    cv2.imwrite(os.path.join(cdir, "outline_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    worst = [(names[i][:-4], names[i + 1][:-4], None if not np.isfinite(jump[i]) else round(float(jump[i]), 2))
             for i in np.argsort(-jump)[:5]]
    rep = {"frames": n, "box": box.tolist(), "not_found": not_found, "median_longer_side_px": med_side,
           "share_of_pairs_over_2x": share, "largest_jumps": worst,
           "area_share_of_frame_median": float(np.median(a) / (1080 * 1920))}
    json.dump(rep, open(os.path.join(cdir, "outline_report.json"), "w"), indent=1)
    print("outlines: %d frames, cat not found in %d" % (n, not_found))
    print("V0 size: the box's longer side is %.0f px in the median kept frame (rule: at least %d) -> %s" % (
        med_side, MIN_SIDE, "meets it" if med_side >= MIN_SIDE else "FAILS"))
    print("V1 steadiness: the outline's area changes by more than %gx in %.1f%% of consecutive pairs "
          "(rule: at most %.0f%%) -> %s" % (MAX_JUMP, 100 * share, 100 * MAX_JUMP_SHARE,
                                           "meets it" if share <= MAX_JUMP_SHARE else "FAILS"))
    print("largest jumps:", worst)
    print("sheet for the look by eye: %s" % os.path.join(cdir, "outline_sheet.jpg"))
    return 11 if med_side < MIN_SIDE else (12 if share > MAX_JUMP_SHARE else 0)


if __name__ == "__main__":
    sys.exit(main())

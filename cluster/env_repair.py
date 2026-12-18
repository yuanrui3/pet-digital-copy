"""Put back files the scratch clean-up deleted from a conda environment, only from copies already on the cluster
(package cache, sister environments) and only when the sha256 recorded at install matches.
python -I env_repair.py ENV [--write]"""
import json, glob, os, sys, csv, hashlib, base64, shutil, collections
root = "/scratch/CLUSTER/USER/claude-pets/"; e = sys.argv[1]; write = "--write" in sys.argv
p = root + e; sis = [s for s in sorted(glob.glob(root + "env-*")) if s != p and os.path.isdir(s)]
cache = [root + "cache/conda-pkgs", "/home/USER/.conda/pkgs"]
def sha(f):
    h = hashlib.sha256(); h.update(open(f, "rb").read()); return h.hexdigest()
res = collections.Counter(); nofix = collections.defaultdict(list); src = collections.Counter()
def put(a, b, mode=None):
    if write:
        os.makedirs(os.path.dirname(b), exist_ok=True); shutil.copyfile(a, b); shutil.copymode(a, b)
for j in glob.glob(p + "/conda-meta/*.json"):
    m = json.load(open(j)); fn = os.path.basename(j)[:-5]
    meta = {x["_path"]: x for x in m.get("paths_data", {}).get("paths", [])}
    for f in m.get("files", []):
        dst = p + "/" + f
        if os.path.lexists(dst): continue
        x = meta.get(f, {}); want = {x.get("sha256"), x.get("sha256_in_prefix")} - {None}
        if x.get("path_type") == "softlink":
            t = None
            for c in [c + "/" + fn for c in cache] + sis:
                if os.path.islink(c + "/" + f): t = os.readlink(c + "/" + f); break
            if t and not os.path.isabs(t):
                res["link"] += 1
                if write: os.makedirs(os.path.dirname(dst), exist_ok=True); os.symlink(t, dst)
            else: res["no copy"] += 1; nofix[m["name"]].append(f)
            continue
        if f.endswith(".pyc"): res["pyc (not needed)"] += 1; continue
        for c in [c + "/" + fn for c in cache] + sis:
            a = c + "/" + f
            if os.path.isfile(a) and (not want or sha(a) in want) and "prefix_placeholder" not in x:
                put(a, dst); res["fixed" if want else "fixed, no sha"] += 1; src[os.path.relpath(c, root).split("/")[0]] += 1; break
        else: res["no copy"] += 1; nofix[m["name"]].append(f)
for sp in glob.glob(p + "/lib/python3*/site-packages"):
    for r in glob.glob(sp + "/*.dist-info/RECORD"):
        for row in csv.reader(open(r, newline="")):
            if not row or row[0].endswith(".pyc"): continue
            dst = os.path.normpath(os.path.join(sp, row[0]))
            if os.path.lexists(dst): continue
            want = base64.urlsafe_b64decode(row[1][7:] + "==").hex() if len(row) > 1 and row[1].startswith("sha256=") else None
            for s in sis:
                for sp2 in glob.glob(s + "/lib/python3*/site-packages"):
                    a = os.path.normpath(os.path.join(sp2, row[0]))
                    if want and os.path.isfile(a) and sha(a) == want: break
                else: continue
                put(a, dst); res["pip fixed"] += 1; src[os.path.basename(s)] += 1; break
            else: res["pip no copy"] += 1; nofix["pip " + os.path.basename(os.path.dirname(r))].append(row[0])
print(e, "WRITE" if write else "dry run", dict(res), dict(src))
for k, v in sorted(nofix.items(), key=lambda t: -len(t[1]))[:40]: print("  ", k, len(v), v[:3])

"""Lists what a torch checkpoint would import when loaded, without loading it (PROTOCOL_CAT.md, "Puppeteer's
automatic rig on the home cat"). A checkpoint is a zip holding a pickle, or a bare pickle, and a pickle can name any
function to call.
  python3 -I pickle_scan.py FILE...
Prints every imported name per file; names outside the short list below are marked UNEXPECTED and make the exit code 1.
Standard library only, so it runs before any environment exists."""
import io
import pickletools
import sys
import zipfile

EXPECTED = {
    "collections.OrderedDict", "collections.defaultdict", "builtins.set", "builtins.dict", "builtins.list",
    "builtins.tuple", "builtins.slice", "builtins.int", "builtins.float", "builtins.bool", "builtins.str",
    "__builtin__.set", "argparse.Namespace",
    "_codecs.encode",   # how Python 3 writes a bytes value in an old-protocol pickle: it only encodes a string
    "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter", "torch._utils._rebuild_parameter_with_state",
    "torch._tensor._rebuild_from_type_v2", "torch.Tensor", "torch.nn.parameter.Parameter", "torch.Size",
    "torch.device", "torch.dtype",
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar", "numpy.ndarray", "numpy.dtype",
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
}


def expected(name):
    return name in EXPECTED or (name.startswith("torch.") and name.endswith("Storage") and name.count(".") == 1)


def names(ops, out):
    """adds to out every module.name a pickle stream would import; ops come from pickletools.genops"""
    memo, last = {}, None
    strings = []
    for op, arg, _ in ops:
        n = op.name
        if n in ("GLOBAL", "INST"):
            out.append(arg.replace(" ", "."))
        elif n == "STACK_GLOBAL":
            out.append(".".join(strings[-2:]) if len(strings) >= 2 else "?.?")
        if n in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"):
            strings.append(arg if isinstance(arg, str) else arg.decode("latin1")); last = strings[-1]
        elif n == "MEMOIZE":
            memo[len(memo)] = last; last = None
        elif n in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = last; last = None
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            if isinstance(memo.get(arg), str):
                strings.append(memo[arg])
            last = None
        else:
            last = None
        if len(strings) > 64:
            del strings[:-8]


def scan(path):
    """-> (names, note). A zip checkpoint: every *.pkl inside. Otherwise the file is read as pickles one after
    another from its start (the old torch format has a few, a plain pickle has one), whatever its size."""
    out, note = [], ""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith(".pkl"):
                    names(pickletools.genops(io.BytesIO(z.read(n))), out)
        return out, note
    done = 0
    with open(path, "rb") as f:
        for k in range(5):
            try:
                names(pickletools.genops(f), out)
                done += 1
            except Exception as e:
                if done == 0:
                    note = "its first pickle could not be read to the end (%s)" % str(e)[:60]
                break
    return out, note


bad = 0
for path in sys.argv[1:]:
    found = {}
    try:
        got, note = scan(path)
        for x in got:
            found[x] = found.get(x, 0) + 1
    except Exception as e:
        print("%s: could not be read as a checkpoint (%s)" % (path, e)); bad = 1; continue
    print(path)
    if note:
        print("  NOT FULLY SCANNED: " + note); bad = 1
    if not found:
        print("  no pickle found"); bad = 1
    for x in sorted(found):
        ok = expected(x)
        bad |= not ok
        print("  %-60s x%d%s" % (x, found[x], "" if ok else "   UNEXPECTED"))
print("PICKLE_SCAN_FLAGGED" if bad else "PICKLE_SCAN_CLEAN")
sys.exit(1 if bad else 0)

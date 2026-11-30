"""Read the patches of one or more scan folders (a folder with scores.tsv, or a run folder holding shard-*/)."""
import csv, glob, json, math, os, sys
import textscore


def shard(s):
    """'i/n' -> (i, n) with 0 <= i < n, or SystemExit naming the problem. Every command that takes --shard checks it
    with this before writing anything, so a typo cannot overwrite a run's files."""
    try: i, n = (int(v) for v in s.split("/"))
    except ValueError: raise SystemExit(f"--shard {s}: give i/n, e.g. 0/4")
    if not 0 <= i < n: raise SystemExit(f"--shard {s}: need 0 <= i < n")
    return i, n


def unknown_scroll(name, known, extra="--ct"):
    """The message for a --scroll that scrolls.json does not have: the closest known names first (a case or digit
    slip, e.g. pherc0306b or PHerc306B), then the full list."""
    import difflib
    known = sorted(k for k in known if not k.startswith("_")); low = {k.lower(): k for k in known}   # _comment etc. are notes
    key = str(name).lower()
    near = [low[key]] if key in low else [low[m] for m in difflib.get_close_matches(key, list(low), n=3, cutoff=0.6)]
    return (f"unknown scroll {name!r}: " + (f"did you mean {' or '.join(near)}? " if near else "")
            + f"Known: {', '.join(known)}; or pass {extra}")
def lattice(box, spacing):
    """--box z0 z1 y0 y1 x0 x1 and --spacing S -> the z, y and x seed ranges scan.py walks (S//2 in from each low edge,
    then every S), or SystemExit naming the problem. Checked before anything is written, so a swapped corner or a box
    narrower than half the spacing stops the run instead of loading the reader and scoring no seeds."""
    if spacing < 1: raise SystemExit(f"--spacing {spacing}: need at least 1")
    axes = []
    for name, lo, hi in zip("zyx", box[0::2], box[1::2]):
        if hi <= lo: raise SystemExit(f"--box {name}: {lo} {hi} is empty; give each axis low then high")
        r = range(lo + spacing // 2, hi, spacing)
        if not r: raise SystemExit(f"--box {name} {lo}..{hi} is narrower than half of --spacing {spacing}: no seeds; widen the box or lower --spacing")
        axes.append(r)
    return axes
def _num(v):
    """A scores.tsv number, or 0 for an empty or missing field (rows that stop early, such as no_sheet, have no secs)."""
    try: return float(v)
    except (TypeError, ValueError): return 0.0
def scan_dirs(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "shard-*"))) if glob.glob(os.path.join(p, "shard-*")) else [p]
    return [d for d in out if os.path.exists(os.path.join(d, "scores.tsv"))]
def not_runs(paths):
    """The paths with no scores.tsv in them or in a shard-*/ below, such as a mistyped run folder."""
    return [p for p in paths if not scan_dirs([p])]
def check_runs(paths):
    """Name each path that holds no scan on stderr; if none of them does, stop (a typo, not an empty run). Shared by
    `prospect.py rank/status/stitch/viewer`, build_viewer.py, stitch.py and vc_export.py, so every reader of run folders says so."""
    import sys
    bad = not_runs(paths)
    for b in bad: print(f"no scores.tsv in {b} or its shard-*/ folders: not a scan run", file=sys.stderr)
    if bad and len(bad) == len(paths): sys.exit(f"nothing to read in {len(bad)} folder(s)")
def scores(d):
    """The whole rows of a folder's scores.tsv as dicts. A last row cut off mid-write (no newline yet) is left out, so a
    job killed while writing it counts that patch as not done, as scan.py's resume does."""
    L = open(os.path.join(d, "scores.tsv")).read().splitlines(True)
    return list(csv.DictReader(L[:1] + [l for l in L[1:] if l.endswith("\n")], delimiter="\t"))
def resume_tsv(tsv, header):
    """Open a scores.tsv for resuming: make it with the header if it is missing, drop a last row cut off mid-write (a
    killed or preempted job leaves one with no newline, and the next row would be appended onto it), and return the
    ids of the rows that are whole. Only a cut-off row is dropped, so that patch is simply run again."""
    if not os.path.exists(tsv): open(tsv, "w").write(header)
    L = open(tsv).read().splitlines(True); keep = L[:1] + [l for l in L[1:] if l.endswith("\n") and l.split("\t")[0].isdigit()]
    if keep != L:
        open(tsv + ".tmp", "w").writelines(keep); os.replace(tsv + ".tmp", tsv)
    return {int(l.split("\t")[0]) for l in keep[1:]}
def candidates(paths):
    """The whole-scroll candidate rule (judge_whole.py, sheet_whole.py): an ok patch with at least 2% confident one-sided
    ink (stroke_a / stroke_b) and the other face under a third of that. Reads a run folder's shard-*/ or, for a one-shard
    scan, its own scores.tsv. Returns (count of every status, candidates best first)."""
    import collections
    st, C = collections.Counter(), []
    for d in scan_dirs(paths):
        for r in scores(d):
            st[r["status"]] += 1
            if r["status"] != "ok": continue
            a, b = float(r["stroke_a"]), float(r["stroke_b"]); hi, lo = max(a, b), min(a, b)
            if hi >= 0.02 and lo < hi / 3:
                C.append(dict(hi=hi, lo=lo, side="a" if a >= b else "b", dir=d, id=int(r["id"]), seed=(r["seed_z"], r["seed_y"], r["seed_x"]), area=float(r["area_cm2"])))
    C.sort(key=lambda c: (c["hi"], c["lo"], os.path.basename(c["dir"]), c["id"]), reverse=True)
    return st, C
def near_pairs(centres, radii):
    """The pairs x < y, in the order of a double loop over x then y, with |centre x - centre y| <= radii[x]: the
    patches stitch.py tries to link. A KD-tree finds them without testing all n^2 / 2 pairs of a large run."""
    import numpy as np
    from scipy.spatial import cKDTree
    if len(centres) < 2: return []
    C, R = np.asarray(centres, float), np.asarray(radii, float)
    cand = cKDTree(C).query_pairs(float(R.max()) * (1 + 1e-9) + 1e-6, output_type="ndarray")   # a superset, checked below
    return sorted((int(x), int(y)) for x, y in cand if np.linalg.norm(C[x] - C[y]) <= R[x])
def meta(d):
    for f in (os.path.join(d, "run.json"), os.path.join(os.path.dirname(d.rstrip("/")), "run.json")):
        if os.path.exists(f): return json.load(open(f))
    return {}
_TS, _LS = {}, {}
def _key(files, *extra):
    """Files' paths with their mtime and size, so a remembered result is used only while the files are unchanged."""
    return tuple((f, s.st_mtime_ns, s.st_size) for f, s in ((f, os.stat(f)) for f in files)) + extra
def _remember(memo, k, fn):
    if k not in memo:
        if len(memo) > 200000: memo.clear()
        memo[k] = fn()
    return memo[k]
def _score(base, u):
    """textscore of a patch's two faces, remembered while their files are unchanged: a long-lived caller (prospect.py
    serve on a run that is still being written) then rescores only the new or rewritten patches, not all of them."""
    fa, fb = base + "_a.png", base + "_b.png"
    return _remember(_TS, _key((fa, fb), u), lambda: textscore.score(fa, fb, u))
def patches(paths, um=None, min_area=0.0, box=None, counts=None, jobs=1):
    """Usable patches of all folders, best text score first. Each: dict with id, dir, base path, scores.
    min_area (cm2) drops patches with less read surface, such as slivers at a sheet's edge, whose scores
    are noisy. Their maps are not read or scored at all, so a high --min-area on a big run is also faster.
    box (z0 z1 y0 y1 x0 x1, as within) keeps only patches whose seed lies in it, again before any map is read, so one
    spot of a whole-scroll run is scored without the rest. counts, a dict, gets "all": the usable patches before box.
    jobs > 1 scores the patches not yet remembered in that many processes first; the scores, and so the list, are the
    same as with one."""
    if box is not None: _check_box(box)
    if counts is not None: counts["all"] = 0
    rows = []; todo = []; dirs = scan_dirs(paths)
    multi = len({os.path.dirname(d.rstrip("/")) for d in dirs if os.path.basename(d.rstrip("/")).startswith("shard-")}) > 1
    for d in dirs:
        u = um or meta(d).get("um") or 8.64; seen = set(); tag = os.path.basename(d.rstrip("/")).replace("shard-", "s")
        if multi and tag != os.path.basename(d.rstrip("/")): tag = os.path.basename(os.path.dirname(d.rstrip("/"))) + "-" + tag   # several runs: keep ids apart
        src = {}                                                         # score_tifxyz folders: which tifxyz and grid window
        if os.path.exists(os.path.join(d, "surfaces.tsv")):
            for r in csv.DictReader(open(os.path.join(d, "surfaces.tsv")), delimiter="\t"):
                src[r["id"]] = f"{os.path.basename(r['tifxyz'].rstrip('/'))} rows {r['r0']}-{r['r1']} cols {r['c0']}-{r['c1']}"
        for r in scores(d):
            base = os.path.join(d, f"p{int(r['id']):04d}")
            if r["status"] != "ok" or r["id"] in seen or not os.path.exists(base + "_a.png") or r["frac_a"] == r["frac_b"]: continue
            seen.add(r["id"])
            if float(r["area_cm2"]) < min_area: continue                  # sliver: drop before reading its maps, not after
            if counts is not None: counts["all"] += 1
            seed = [int(float(r[k])) for k in ("seed_z", "seed_y", "seed_x")]
            if box is not None and not _in_box(seed, box): continue       # outside the spot: not read either
            todo.append((r, d, base, u, tag, src.get(r["id"], ""), seed))
    if jobs > 1: _score_many([(t[2], t[3]) for t in todo], jobs)
    for r, d, base, u, tag, where, seed in todo:
        s, ta, tb = _score(base, u)
        rows.append(dict(id=f"{tag}-{int(r['id'])}", dir=d, base=base, um=u, seed=seed,
                         tracked=float(r["tracked"]), area=float(r["area_cm2"]), fa=float(r["frac_a"]), fb=float(r["frac_b"]), ts=abs(s), side="a" if s > 0 else "b", ta=ta, tb=tb,
                         src=where))
    return sorted(rows, key=lambda r: -r["ts"])
def take(args, flag, conv=int, n=1, default=None):
    """Remove flag and its n values from the argument list args (in place) and return them converted (a list when n > 1),
    or default when flag is absent. A missing or unreadable value stops with a one-line message, not a traceback."""
    if flag not in args: return default
    i = args.index(flag); vals = args[i + 1:i + 1 + n]
    vals = vals[:next((k for k, v in enumerate(vals) if v.startswith("--")), len(vals))]   # stop at the next flag
    try:
        if len(vals) < n: raise ValueError
        out = [conv(v) for v in vals]
    except ValueError:
        sys.exit(f"{flag}: give {n} {'number' if n == 1 else 'numbers'}" + (f" (got {' '.join(vals)})" if vals else ""))
    del args[i:i + 1 + n]
    return out if n > 1 else out[0]
def check_args(args, need, doc):
    """After the flags are taken: stop on a leftover --option (a typo would else be read as a run folder) or on fewer
    than need plain arguments, printing the usage line of the script's docstring doc."""
    odd = [a for a in args if a.startswith("--")]
    use = next((l[l.lower().index("usage:"):] for l in (doc or "").splitlines() if "usage:" in l.lower()), "")
    if odd: sys.exit(f"unknown option {odd[0]}" + (f"\n{use}" if use else ""))
    if len(args) < need: sys.exit(use or f"give {need} or more arguments")
def check_out_file(flag, path, image=False):
    """Stop before any scoring if an output file cannot be written: its folder is missing, or (image) PIL has no writer
    for its extension. Otherwise a long run would be scored first and then fail with a traceback at the very end."""
    d = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(d): sys.exit(f"{flag} {path}: folder {d} does not exist")
    if image:
        from PIL import Image
        ext = os.path.splitext(path)[1].lower()
        if ext not in Image.registered_extensions() or Image.registered_extensions()[ext] not in Image.SAVE:
            sys.exit(f"{flag} {path}: give an image file name (.png or .jpg)")
def check_count(flag, n, least=1):
    """Stop on a count below least: a negative N would otherwise slice from the end of the best-first list (all but N)."""
    if n < least: sys.exit(f"{flag} {n}: give {least} or more")
    return n
def check_jobs(jobs):
    """The process count to use for --jobs: 0 means one per CPU core; below 0 stops the command."""
    if jobs < 0: sys.exit(f"--jobs {jobs}: give 1 or more processes, or 0 for one per CPU core")
    return jobs or (os.cpu_count() or 1)
def _score_many(items, jobs):
    """Fill the score memory for (base, um) items it does not hold yet, in jobs processes (a cold whole-scroll run)."""
    from concurrent.futures import ProcessPoolExecutor
    keys = [(_key((b + "_a.png", b + "_b.png"), u), b, u) for b, u in items]; keys = [k for k in keys if k[0] not in _TS]
    if len(keys) < 2: return
    with ProcessPoolExecutor(min(jobs, len(keys))) as ex:
        out = ex.map(textscore.score, [b + "_a.png" for _, b, _ in keys], [b + "_b.png" for _, b, _ in keys], [u for *_, u in keys],
                     chunksize=max(1, len(keys) // (8 * jobs)))
        for (k, _, _), v in zip(keys, out): _remember(_TS, k, lambda v=v: v)
def _check_box(box):
    z0, z1, y0, y1, x0, x1 = box
    if not (z0 < z1 and y0 < y1 and x0 < x1):                             # a swapped pair would silently keep nothing
        sys.exit(f"--within {' '.join(map(str, box))}: give Z0 Z1 Y0 Y1 X0 X1, each low edge below its high edge")
def _in_box(seed, box):
    return box[0] <= seed[0] < box[1] and box[2] <= seed[1] < box[3] and box[4] <= seed[2] < box[5]
def within(P, box):
    """The patches whose seed (z y x) lies in box = z0 z1 y0 y1 x0 x1 (low edges in, high edges out), order kept."""
    _check_box(box)
    return [p for p in P if _in_box(p["seed"], box)]
def apart(P, dist):
    """Greedy non-maximum suppression on seeds: walk P best first and keep a patch only if its seed is at least dist
    voxels from every seed kept so far, so neighbouring tiles of one bright spot count once in a hit list. Kept seeds
    are bucketed in a grid of dist-sized cells, so each patch checks only the 27 cells around it."""
    if not (dist > 0 and dist != float("inf")):                            # 0, a minus sign or nan would keep every tile
        sys.exit(f"--apart {dist:g}: give a distance in voxels above 0, e.g. --apart 300")
    grid, keep = {}, []
    for p in P:
        z, y, x = (float(v) for v in p["seed"]); c = (int(z // dist), int(y // dist), int(x // dist))
        near = (q for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) for q in grid.get((c[0] + dz, c[1] + dy, c[2] + dx), ()))
        if any((z - a) ** 2 + (y - b) ** 2 + (x - e) ** 2 < dist * dist for a, b, e in near): continue
        grid.setdefault(c, []).append((z, y, x)); keep.append(p)
    return keep
def letters(p, faces=None):
    """letterscore.py on a patch's saved maps: the ink face against the other. The PNGs are ds4 reads stored as
    (prob - 0.25) / 0.5 x 255, with 0 where the patch is not tracked, so a pixel is 4 voxels. faces names the two
    files (ink, back) when they are not a/b, as for stitched sheets (sheetK_ink.png, sheetK_back.png)."""
    fs = [f"{p['base']}_{s}.png" for s in (faces or (p["side"], "b" if p["side"] == "a" else "a"))]
    L = _remember(_LS, _key(fs, p["um"]), lambda: _letters(fs, p["um"]))     # like _score: unchanged maps are not rescored
    return dict(L) if L else L
def _letters_many(P, jobs):
    """Fill the letterscore memory for the patches it does not hold yet, in jobs processes."""
    from concurrent.futures import ProcessPoolExecutor
    todo = []
    for p in P:
        fs = [f"{p['base']}_{s}.png" for s in (p["side"], "b" if p["side"] == "a" else "a")]; k = _key(fs, p["um"])
        if k not in _LS: todo.append((k, fs, p["um"]))
    if len(todo) < 2: return
    with ProcessPoolExecutor(min(jobs, len(todo))) as ex:
        out = ex.map(_letters, [t[1] for t in todo], [t[2] for t in todo], chunksize=max(1, len(todo) // (8 * jobs)))
        for (k, _, _), v in zip(todo, out): _remember(_LS, k, lambda v=v: v)
def _letters(fs, um):
    import numpy as np, letterscore
    from PIL import Image
    a, b = (np.asarray(Image.open(f).convert("L"), np.float32) for f in fs)
    if a.shape != b.shape: return None
    return letterscore.score_maps(0.25 + a / 510, 0.25 + b / 510, (a > 0) | (b > 0), um * 4)
def status(paths):
    """Progress of score_tifxyz folders: per folder done/expected, missing ids and how many rows of each status
    (ok read, noct off the scan, small, ...), then per set of shards
    made from the same surfaces, the ids no folder has (a shard never run, or cut off) and, from the set's mean seconds
    per patch, about how long the fullest shard has left if every shard runs side by side. Folders without a
    job count in run.json (older runs, scan.py runs) report done only. `prospect.py scan` runs count their lattice seeds
    (from box and spacing in run.json, as scan.py lays them) and take the shard from the shard-i folder name."""
    rows, sets = [], {}
    for d in scan_dirs(paths):
        m = meta(d); n = m.get("jobs"); si, sn = (int(v) for v in str(m.get("shard") or "0/1").split("/"))
        if n is None and m.get("box") and m.get("spacing"):                  # a prospect.py scan run
            try: n = math.prod(len(r) for r in lattice(m["box"], int(m["spacing"])))   # the seeds scan.py walks
            except SystemExit: n = None                                      # a box scan.py would refuse: count unknown
            b = os.path.basename(d.rstrip("/")); sh = b.startswith("shard-") and b[6:].isdigit()
            sn = int(m.get("shards") or (0 if sh else 1)); si = int(b[6:]) if sh else 0
            if not 0 <= si < sn: n, si, sn = None, 0, 1                    # older run.json without a shard count
        T = scores(d); ids = {int(r["id"]) for r in T}
        kinds = {}
        for r in T: k = (r.get("status") or "?").strip(); kinds[k] = kinds.get(k, 0) + 1     # ok / noct / small / no_sheet ...
        want = {i for i in range(n) if i % sn == si} if n is not None else None
        secs = sum(_num(r.get("secs")) for r in T); miss = None if want is None else sorted(want - ids)
        rows.append(dict(dir=d, done=len(ids & want) if want is not None else len(ids), expected=None if want is None else len(want),
                         missing=miss, shard=f"{si}/{sn}", kinds=dict(sorted(kinds.items(), key=lambda t: -t[1])), secs=secs,
                         left_s=secs / len(T) * len(miss) if miss and T and secs > 0 else None))   # this folder's pace so far
        if n is not None:
            k = json.dumps([m.get("surfaces"), m.get("crop"), m.get("tile"), m.get("box"), m.get("spacing"), n, sn]); s = sets.setdefault(k, dict(jobs=n, n=sn, ids=set(), shards=set(), dirs=[], secs=0.0, rows=0))
            s["ids"] |= ids; s["shards"].add(si); s["dirs"].append(d); s["secs"] += secs; s["rows"] += len(T)
    groups = []
    for s in sets.values():
        miss = sorted(set(range(s["jobs"])) - s["ids"]); pace = s["secs"] / s["rows"] if s["rows"] and s["secs"] > 0 else None
        per = [sum(1 for i in miss if i % s["n"] == k) for k in range(s["n"])]   # shards run side by side: the fullest one sets the time
        groups.append(dict(jobs=s["jobs"], shards=s["n"], have=sorted(s["shards"]), missing=miss, dirs=s["dirs"],
                           left_s=pace * max(per) if miss and pace else None))
    return rows, groups
LCOLS = ("letter_score", "letters", "fails")
COLS = ("rank", "id", "text_score", "side", "bright_a", "bright_b", "area_cm2", "tracked", "seed_z", "seed_y", "seed_x", "um", "src", "png")
def write_tsv(P, path, with_letters=False, jobs=1):
    """All patches, best first, one row each: scores, seed, source tifxyz window and the ink-side PNG, for sorting and
    merging runs in a spreadsheet or script. with_letters adds letterscore.py on each patch's ink face (letter_score,
    letters, fails; blank where the two faces differ in size). jobs > 1 runs letterscore in that many processes first,
    with the same table."""
    if with_letters and jobs > 1: _letters_many(P, jobs)
    with open(path, "w") as f:
        f.write("\t".join(COLS + (LCOLS if with_letters else ())) + "\n")
        for i, p in enumerate(P):
            row = [i + 1, p["id"], f"{p['ts']:.4f}", p["side"], f"{p['fa']:.4f}", f"{p['fb']:.4f}", f"{p['area']:.3f}", f"{p['tracked']:.3f}",
                   *p["seed"], p["um"], p.get("src", ""), f"{p['base']}_{p['side']}.png"]
            if with_letters:
                L = letters(p) or {}; row += [L.get("score", ""), L.get("letters", ""), L.get("fails", "")]
            f.write("\t".join(map(str, row)) + "\n")

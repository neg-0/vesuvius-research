"""Tests of the geometry, volume reading and file-format code, on small synthetic volumes. No network, no torch.
Run from this folder: python -m pytest -q
These check the code paths; what the tool finds on real scroll data is in the README ("What has been checked").
"""
import json, os, re, subprocess, sys
import numpy as np
import pytest
import tifffile
from lazyvol import LazyVol
import grow, runs

HERE = os.path.dirname(os.path.abspath(__file__))


def write_zarr(folder, vol, chunk=32, level=0, dtype="|u1"):
    """Minimal OME-Zarr v2 level, uncompressed, '.'-separated keys, as LazyVol reads it."""
    d = os.path.join(folder, str(level)); os.makedirs(d, exist_ok=True)
    json.dump(dict(zarr_format=2, shape=list(vol.shape), chunks=[chunk] * 3, dtype=dtype, compressor=None, fill_value=0,
                   order="C", filters=None), open(os.path.join(d, ".zarray"), "w"))
    for i in range(0, vol.shape[0], chunk):
        for j in range(0, vol.shape[1], chunk):
            for k in range(0, vol.shape[2], chunk):
                c = np.zeros((chunk,) * 3, np.uint8); b = vol[i:i + chunk, j:j + chunk, k:k + chunk]; c[:b.shape[0], :b.shape[1], :b.shape[2]] = b
                if c.any(): open(os.path.join(d, f"{i // chunk}.{j // chunk}.{k // chunk}"), "wb").write(c.tobytes())
    return folder


def sheet(shape=(96, 96, 96), z0=48.0, tilt=0.15, width=1.6):
    """m7-like volume: one bright ridge on the plane z = z0 + tilt * (y - 48)."""
    z, y, x = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    d = (z - (z0 + tilt * (y - 48))) / np.sqrt(1 + tilt ** 2)
    return (255 * np.exp(-(d / width) ** 2)).astype(np.uint8), lambda p: (p[..., 0] - (z0 + tilt * (p[..., 1] - 48))) / np.sqrt(1 + tilt ** 2)


def test_lazyvol_local_zarr_matches_array(tmp_path):
    rng = np.random.default_rng(0); vol = rng.integers(1, 255, (70, 50, 40), dtype=np.uint8)   # shape not a chunk multiple
    lv = LazyVol(write_zarr(str(tmp_path / "v.zarr"), vol))
    assert list(lv.shape) == [70, 50, 40]
    pts = np.array([[0, 0, 0], [69, 49, 39], [33, 17, 5], [40, 31, 32]], float).T
    assert np.array_equal(lv.sample(pts), vol[tuple(pts.astype(int))].astype(np.float32))
    assert np.array_equal(lv.block((-2, 10, 30), (5, 20, 45))[2:, :, :10], vol[0:5, 10:20, 30:40])
    assert lv.block((-2, 10, 30), (5, 20, 45))[:2].sum() == 0                    # outside the volume reads 0
    mid = lv.sample(np.array([[10.5], [3.0], [3.0]]))[0]
    assert mid == pytest.approx((float(vol[10, 3, 3]) + float(vol[11, 3, 3])) / 2)   # trilinear


def test_lazyvol_missing_chunk_is_zero_and_dtype_checked(tmp_path):
    vol = np.zeros((64, 64, 64), np.uint8); vol[40:, 40:, 40:] = 7
    lv = LazyVol(write_zarr(str(tmp_path / "v.zarr"), vol))                       # only chunk 1.1.1 is written
    assert lv.sample(np.array([[5.0], [5.0], [5.0]]))[0] == 0 and lv.sample(np.array([[50.0], [50.0], [50.0]]))[0] == 7
    write_zarr(str(tmp_path / "f.zarr"), vol.astype(np.uint8), dtype="<f4")
    with pytest.raises(ValueError): LazyVol(str(tmp_path / "f.zarr"))
    with pytest.raises(FileNotFoundError): LazyVol(str(tmp_path / "f.zarr"), level=3)
    cd = tmp_path / "cache"; z = write_zarr(str(tmp_path / "v.zarr"), vol)       # disk cache: reused, and a broken file is refetched
    LazyVol(z, cache_dir=str(cd)).block((0, 0, 0), (64, 64, 64))
    assert sorted(os.listdir(cd)) == [f"{i}_{j}_{k}.npy" for i in (0, 1) for j in (0, 1) for k in (0, 1)]   # no .tmp left
    (cd / "1_1_1.npy").write_bytes(b"\x93NUMPY trunc")                          # a run killed mid-write
    assert np.array_equal(LazyVol(z, cache_dir=str(cd)).block((0, 0, 0), (64, 64, 64)), vol)
    assert np.load(cd / "1_1_1.npy").shape == (32, 32, 32)


def test_lazyvol_refetches_a_cut_off_chunk_and_names_a_broken_one(tmp_path):
    vol = np.random.default_rng(2).integers(1, 255, (32, 32, 32), dtype=np.uint8)
    lv = LazyVol(write_zarr(str(tmp_path / "v.zarr"), vol)); calls = []
    def flaky(url):
        calls.append(url); raw = open(url, "rb").read(); return raw[:len(raw) // 2] if len(calls) == 1 else raw
    lv._read = flaky; lv.local = False                                            # act like a remote store
    assert np.array_equal(lv.block((0, 0, 0), (32, 32, 32)), vol) and len(calls) == 2
    lv2 = LazyVol(write_zarr(str(tmp_path / "w.zarr"), vol)); lv2._read = lambda url: b"junk"
    with pytest.raises(IOError, match="does not decode"): lv2.block((0, 0, 0), (32, 32, 32))


def test_seed_frame_snaps_to_sheet_and_none_off_sheet(tmp_path):
    vol, dist = sheet(); m7 = LazyVol(write_zarr(str(tmp_path / "m7.zarr"), vol))
    p0, n, U, V, *_ = grow.seed_frame(m7, np.array([52.0, 48.0, 48.0]))
    assert abs(dist(p0)) < 1.0                                                    # snapped onto the ridge
    want = np.array([1.0, -0.15, 0]) / np.sqrt(1 + 0.15 ** 2)
    assert abs(abs(n @ want) - 1) < 0.02                                          # normal fitted by PCA
    assert abs(U @ n) < 1e-5 and abs(V @ n) < 1e-5 and abs(U @ V) < 1e-5
    assert grow.seed_frame(m7, np.array([15.0, 48.0, 48.0])) is None             # 30 vx from any sheet


def test_seed_frame_normal_sign_does_not_depend_on_lapack(tmp_path, monkeypatch):
    """eigh may return either sign of an eigenvector; the frame (and so faces a/b and the grid) must not change."""
    vol, _ = sheet(); m7 = LazyVol(write_zarr(str(tmp_path / "m7.zarr"), vol))
    a = grow.seed_frame(m7, np.array([52.0, 48.0, 48.0]))
    eigh = np.linalg.eigh
    monkeypatch.setattr(np.linalg, "eigh", lambda m: (lambda w, v: (w, -v))(*eigh(m)))
    b = grow.seed_frame(m7, np.array([52.0, 48.0, 48.0]))
    for x, y in zip(a[1:4], b[1:4]): assert np.allclose(x, y)


def test_seed_frame_is_none_next_to_a_lone_sheet_voxel(tmp_path):
    vol = np.zeros((64, 64, 64), np.uint8); vol[40, 32, 32] = 255                # an isolated speck in the prediction
    m7 = LazyVol(write_zarr(str(tmp_path / "m7.zarr"), vol))
    assert grow.seed_frame(m7, np.array([36.0, 32.0, 32.0])) is None


def test_grow_tracks_a_tilted_sheet(tmp_path):
    vol, dist = sheet(); m7 = LazyVol(write_zarr(str(tmp_path / "m7.zarr"), vol))
    p0, n, U, V, *_ = grow.seed_frame(m7, np.array([50.0, 48.0, 48.0]))
    P, ok, N = grow.grow(m7, p0, n, U, V, half_nodes=8)
    assert P.shape == (17, 17, 3) and ok.mean() > 0.95
    assert np.abs(dist(P[ok])).max() < 1.0                                        # every node on the sheet
    gap = np.linalg.norm(np.diff(P, axis=1), axis=-1); gap = gap[ok[:, 1:] & ok[:, :-1]]
    assert 3.5 < np.median(gap) < 4.6                                             # 4 vx node spacing
    D, valid, Nd = grow.densify(P, ok, 4)
    assert valid.mean() > 0.9 and np.abs(dist(D[valid])).max() < 1.0


def test_render_fast_samples_along_normal(tmp_path):
    vol, dist = sheet(); m7 = LazyVol(write_zarr(str(tmp_path / "m7.zarr"), vol))
    p0, n, U, V, *_ = grow.seed_frame(m7, np.array([50.0, 48.0, 48.0]))
    P, ok, N = grow.grow(m7, p0, n, U, V, half_nodes=6); D, valid, Nd = grow.densify(P, ok, 4)
    st = grow.render_fast(m7, D, Nd, 17, valid=valid)                             # render the ridge itself as "CT"
    prof = st[:, valid].mean(1)
    assert st.shape[0] == 17 and prof.argmax() == 8 and prof[8] > 200 and prof[0] < 20 and prof[16] < 20



def test_render_fast_reads_only_what_valid_pixels_need(tmp_path):
    rng = np.random.default_rng(2); vol = rng.integers(1, 255, (64, 160, 160), dtype=np.uint8)
    z = write_zarr(str(tmp_path / "ct.zarr"), vol, chunk=16)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64); D = np.stack([32 + 0.1 * (yy - 64), yy + 16, xx + 16], -1).astype(np.float32)
    Nd = np.broadcast_to(np.array([1.0, -0.1, 0]) / np.sqrt(1.01), D.shape).astype(np.float32).copy()
    valid = (yy - 64) ** 2 + (xx - 64) ** 2 < 56 ** 2                              # round patch: tile corners are partly valid
    whole = LazyVol(z); a = grow.render_fast(whole, D, Nd, 9, tile=32)
    part = LazyVol(z); b = grow.render_fast(part, D, Nd, 9, tile=32, valid=valid)
    assert np.array_equal(b[:, valid], a[:, valid]) and not b[:, ~valid].any()       # same values where valid, 0 elsewhere
    assert len(part.cache) < len(whole.cache)                                         # fewer chunks read


def test_lazyvol_cache_cap_keeps_output_and_bounds_memory(tmp_path):
    vol, _ = sheet((96, 160, 160)); rng = np.random.default_rng(1); vol = np.maximum(vol, rng.integers(0, 40, vol.shape, dtype=np.uint8))
    z = write_zarr(str(tmp_path / "ct.zarr"), vol, chunk=16)
    yy, xx = np.mgrid[2:150, 2:150].astype(np.float64); D = np.stack([48 + 0.15 * (yy - 48), yy, xx], -1)
    Nd = np.broadcast_to(np.array([1.0, -0.15, 0]) / np.sqrt(1.0225), D.shape).copy(); valid = np.ones(D.shape[:2], bool)
    full = LazyVol(z); a = grow.render_fast(full, D, Nd, 9, tile=32, valid=valid)
    cap = 40 * 16 ** 3 / 1e9; small = LazyVol(z, max_cache_gb=cap); b = grow.render_fast(small, D, Nd, 9, tile=32, valid=valid)
    assert np.array_equal(a, b)
    assert small.max_chunks == 40 and len(small.cache) <= 40 < len(full.cache)
    assert np.array_equal(small.block((0, 0, 0), (96, 160, 160)), vol)            # a read larger than the cap is still whole

def test_export_tifxyz_roundtrip(tmp_path):
    G = 9; P = np.zeros((G, G, 3), np.float32); ii, jj = np.mgrid[:G, :G]
    P[..., 0] = 500 + 0.5 * ii; P[..., 1] = 1000 + 4 * ii; P[..., 2] = 2000 + 4 * jj
    ok = np.zeros((G, G), bool); ok[2:7, 1:8] = True; ok[4, 4] = False
    np.savez(tmp_path / "p0001.npz", P=P, ok=ok, n0=np.array([1.0, 0, 0]))
    out = tmp_path / "p0001.tifxyz"
    subprocess.check_call([sys.executable, os.path.join(HERE, "export_tifxyz.py"), str(tmp_path / "p0001.npz"), str(out), "--scroll", "S"])
    x, y, z = (tifffile.imread(out / f"{a}.tif") for a in "xyz")
    assert x.shape == (5, 7) and x.dtype == np.float32                            # cropped to the tracked rows/cols
    m = ok[2:7, 1:8]
    assert np.array_equal(x > 0, m) and np.array_equal(z > 0, m) and (x[~m] == -1).all()
    assert np.array_equal(z[m], P[2:7, 1:8, 0][m]) and np.array_equal(y[m], P[2:7, 1:8, 1][m]) and np.array_equal(x[m], P[2:7, 1:8, 2][m])
    meta = json.load(open(out / "meta.json"))
    assert meta["format"] == "tifxyz" and meta["scale"] == [0.25, 0.25] and meta["scroll"] == "S"
    assert meta["bbox"][0] == [2004.0, 1008.0, 501.0]


def test_empty_scan_folder(tmp_path):
    d = tmp_path / "scan"; d.mkdir()
    (d / "scores.tsv").write_text("id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\n0\t1\t2\t3\tno_sheet\n")
    assert runs.patches([str(d)]) == []
    r = subprocess.run([sys.executable, os.path.join(HERE, "prospect.py"), "rank", str(d), "--sheet", str(tmp_path / "s.png")],
                       capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0 and "0 usable patches" in r.stdout and not (tmp_path / "s.png").exists()


def test_judge_whole_rule(tmp_path):
    d = tmp_path / "whole" / "shard-0"; d.mkdir(parents=True)
    head = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = ["1\t10\t20\t30\tok\t0.9\t0.5\t0.1\t0.1\t1\t1\t0.0300\t0.0050\t9",    # hit: 3% one side, other under a third
            "2\t11\t21\t31\tok\t0.9\t0.5\t0.1\t0.1\t1\t1\t0.0300\t0.0200\t9",    # both faces: not a hit
            "3\t12\t22\t32\tok\t0.9\t0.5\t0.1\t0.1\t1\t1\t0.0100\t0.0000\t9",    # under 2%: not a hit
            "4\t13\t23\t33\tno_sheet"]
    (d / "scores.tsv").write_text(head + "\n".join(rows) + "\n")
    out = subprocess.run([sys.executable, os.path.join(HERE, "judge_whole.py"), str(tmp_path / "whole")], capture_output=True, text=True, check=True).stdout
    assert "HITS" in out and "p0001" in out and "p0002" not in out and "p0003" not in out and "'no_sheet': 1" in out


def test_judge_and_sheet_read_a_one_shard_run_and_refuse_a_typo(tmp_path):
    from PIL import Image
    d = tmp_path / "one"; d.mkdir()                                                 # prospect.py scan with one shard: no shard-*/
    head = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = ["1\t10\t20\t30\tok\t0.9\t0.5\t0.1\t0.1\t1\t1\t0.0300\t0.0050\t9",
            "5\t14\t24\t34\tok\t0.9\t0.1\t0.1\t0.1\t1\t1\t0.0010\t0.0400\t9"]    # a hit, but only 0.1 cm2
    (d / "scores.tsv").write_text(head + "\n".join(rows) + "\n")
    for i, side in ((1, "a"), (5, "b")): Image.new("L", (64, 64), 128).save(d / f"p{i:04d}_{side}.png")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True)
    r = run(os.path.join(HERE, "judge_whole.py"), str(d))
    assert r.returncode == 0 and "HITS" in r.stdout and "p0001" in r.stdout and "p0005" in r.stdout and "'ok': 2" in r.stdout
    r = run(os.path.join(HERE, "sheet_whole.py"), str(d), "6", str(tmp_path / "s.png"))
    assert r.returncode == 0 and "p0001" in r.stdout and "p0005" not in r.stdout and "1 candidates" in r.stdout and (tmp_path / "s.png").exists()
    for script, extra in (("judge_whole.py", []), ("sheet_whole.py", ["6", str(tmp_path / "t.png")])):
        r = run(os.path.join(HERE, script), str(tmp_path / "eno"), *extra)
        assert r.returncode != 0 and "not a scan run" in r.stderr and not (tmp_path / "t.png").exists()


def _fake_run(folder, pid, z0, ts_blobs):
    """A scan folder with one ok patch: a flat 41x41 node grid on z = z0 and face images from test_smoke's blobs."""
    from test_smoke import blobs, blank, save
    os.makedirs(folder, exist_ok=True); G = 41; ii, jj = np.mgrid[:G, :G]
    P = np.stack([np.full((G, G), z0, np.float32), 1000 + 4 * ii, 2000 + 4 * jj], -1).astype(np.float32); ok = np.ones((G, G), bool); ok[:3] = False
    np.savez(os.path.join(folder, f"p{pid:04d}.npz"), P=P, ok=ok, n0=np.array([1.0, 0, 0]))
    save(os.path.join(folder, f"p{pid:04d}_a.png"), blobs(ts_blobs)); save(os.path.join(folder, f"p{pid:04d}_b.png"), blank())
    with open(os.path.join(folder, "scores.tsv"), "a") as f:
        if f.tell() == 0: f.write("id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\n")
        f.write(f"{pid}\t{z0}\t1080\t2080\tok\t0.9\t0.5\t0.20\t0.01\n")


def test_export_every_keeps_vc_step(tmp_path):
    G = 41; ii, jj = np.mgrid[:G, :G]; P = np.stack([np.full((G, G), 9.0), 4.0 * ii, 4.0 * jj], -1); ok = np.ones((G, G), bool); ok[:2] = False
    from export_tifxyz import write_tifxyz
    n = write_tifxyz(P, ok, str(tmp_path / "s"), every=5)
    x = tifffile.imread(tmp_path / "s" / "x.tif"); y = tifffile.imread(tmp_path / "s" / "y.tif")
    assert json.load(open(tmp_path / "s" / "meta.json"))["scale"] == [0.05, 0.05]
    assert np.allclose(np.diff(x, axis=1), 20) and np.allclose(np.diff(y, axis=0), 20) and n == x.size   # 20 vx apart, all tracked


def test_vc_export_and_run_ids(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 700)):
        _fake_run(str(tmp_path / run / "shard-0"), 1, z0, [(64, 64), (64, 192), (192, 64), (192, 192)])
    ids = [p["id"] for p in runs.patches([str(tmp_path / "runA"), str(tmp_path / "runB")])]
    assert sorted(ids) == ["runA-s0-1", "runB-s0-1"]                                # no clash between runs
    out = tmp_path / "vc"
    subprocess.check_call([sys.executable, os.path.join(HERE, "vc_export.py"), str(out), str(tmp_path / "runA"), str(tmp_path / "runB"), "--m7", "S/m7.zarr"])
    pc = json.load(open(out / "prospector_hits.json"))
    assert pc["vc_pointcollections_json_version"] == "1"
    pts = pc["collections"]["1"]["points"]; assert len(pts) == 2
    for p in pts.values():
        x, y, z = p["p"]; assert z in (500.0, 700.0) and 1000 <= y <= 1160 and 2000 <= x <= 2160   # x y z, on the sheet
    sh = (out / "grow.sh").read_text()
    assert "--resume paths/prospector_runA-s0-1 " in sh and "vesuvius-challenge-open-data" in sh and "S/m7.zarr" in sh
    assert json.load(open(out / "paths" / "prospector_runA-s0-1" / "meta.json"))["scale"] == [0.05, 0.05]


def test_vc_export_within_hands_over_only_the_spot(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 700)):
        _fake_run(str(tmp_path / run / "shard-0"), 1, z0, [(64, 64), (64, 192), (192, 64), (192, 192)])
    out = tmp_path / "vc"; R = [str(tmp_path / "runA"), str(tmp_path / "runB")]
    subprocess.check_call([sys.executable, os.path.join(HERE, "vc_export.py"), str(out), *R, "--m7", "S/m7.zarr", "--within", "600", "800", "0", "5000", "0", "5000"])
    assert sorted(os.listdir(out / "paths")) == ["prospector_runB-s0-1"]
    assert [p["p"][2] for p in json.load(open(out / "prospector_hits.json"))["collections"]["1"]["points"].values()] == [700.0]
    r = subprocess.run([sys.executable, os.path.join(HERE, "vc_export.py"), str(tmp_path / "vc2"), *R, "--within", "0", "100", "0", "5000", "0", "5000"], capture_output=True, text=True)
    assert r.returncode != 0 and "with seeds in the --within box" in r.stderr

def test_stitch_within_joins_only_the_spot(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 700)):                                      # two spots, each a sheet of two overlapping patches
        for pid in (1, 2): _fake_run(str(tmp_path / run / "shard-0"), pid, z0, [(64, 64), (64, 192), (192, 64), (192, 192)][:pid + 2])
    R = [str(tmp_path / "runA"), str(tmp_path / "runB")]; box = ["600", "800", "0", "5000", "0", "5000"]
    subprocess.check_call([sys.executable, os.path.join(HERE, "prospect.py"), "stitch", *R, "--out", str(tmp_path / "st"), "--within", *box])
    S = json.load(open(tmp_path / "st" / "sheets.json")); assert [sorted(s["patches"]) for s in S] == [["runB-s0-1", "runB-s0-2"]]
    subprocess.check_call([sys.executable, os.path.join(HERE, "prospect.py"), "stitch", *R, "--out", str(tmp_path / "all")])
    assert len(json.load(open(tmp_path / "all" / "sheets.json"))) == 2                       # without it, both spots
    r = subprocess.run([sys.executable, os.path.join(HERE, "stitch.py"), str(tmp_path / "none"), *R, "--within", "0", "100", *box[2:]], capture_output=True, text=True)
    assert r.returncode != 0 and "with seeds in the --within box" in r.stderr and not (tmp_path / "none").exists()

def test_stitch_jobs_joins_the_same_sheets(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 700)):
        for pid in (1, 2): _fake_run(str(tmp_path / run / "shard-0"), pid, z0, [(64, 64), (64, 192), (192, 64), (192, 192)][:pid + 2])
    R = [str(tmp_path / "runA"), str(tmp_path / "runB")]
    for j in ("1", "3"): subprocess.check_call([sys.executable, os.path.join(HERE, "prospect.py"), "stitch", *R, "--out", str(tmp_path / f"st{j}"), "--jobs", j])
    assert open(tmp_path / "st1" / "sheets.json").read() == open(tmp_path / "st3" / "sheets.json").read()
    assert sorted(os.listdir(tmp_path / "st1")) == sorted(os.listdir(tmp_path / "st3"))
    subprocess.check_call([sys.executable, os.path.join(HERE, "stitch.py"), str(tmp_path / "st0"), *R, "--jobs", "0"])   # 0 = all cores
    assert open(tmp_path / "st1" / "sheets.json").read() == open(tmp_path / "st0" / "sheets.json").read()
    r = subprocess.run([sys.executable, os.path.join(HERE, "stitch.py"), str(tmp_path / "stx"), *R, "--jobs", "-1"], capture_output=True, text=True)
    assert r.returncode != 0 and "1 or more" in r.stderr and not (tmp_path / "stx").exists()

def test_score_tifxyz_bad_crop_tile_or_scroll_stop_before_out_is_made(tmp_path):
    import score_tifxyz
    out = str(tmp_path / "out"); base = [str(tmp_path / "seg"), "--out", out, "--ct", "x.zarr"]
    for extra, msg in ((["--crop", "50", "10", "0", "20"], "--crop 50 10 0 20"), (["--crop", "0", "10", "-5", "20"], "0 <= c0 < c1"),
                       (["--tile", "1"], "--tile 1: need at least 2")):
        with pytest.raises(SystemExit) as e: score_tifxyz.main(base + extra)
        assert msg in str(e.value), e.value
    with pytest.raises(SystemExit) as e: score_tifxyz.main([str(tmp_path / "seg"), "--out", out, "--scroll", "PHerc9999"])
    assert "unknown scroll 'PHerc9999'" in str(e.value) and "Known: PHerc0306B" in str(e.value)
    assert not os.path.exists(out)

def test_vc_export_apart_hands_over_one_hit_per_spot(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 520), ("runC", 900)):                    # A and B: one spot; C far away
        _fake_run(str(tmp_path / run / "shard-0"), 1, z0, [(64, 64), (64, 192), (192, 64), (192, 192)][:{"runA": 4, "runB": 3, "runC": 1}[run]])
    out = tmp_path / "vc"; R = [str(tmp_path / r) for r in ("runA", "runB", "runC")]
    subprocess.check_call([sys.executable, os.path.join(HERE, "vc_export.py"), str(out), *R, "--m7", "S/m7.zarr", "-n", "2", "--apart", "100"])
    assert sorted(os.listdir(out / "paths")) == ["prospector_runA-s0-1", "prospector_runC-s0-1"]   # B is A's weaker neighbour
    subprocess.check_call([sys.executable, os.path.join(HERE, "vc_export.py"), str(tmp_path / "vc2"), *R, "--m7", "S/m7.zarr", "-n", "2"])
    assert "prospector_runB-s0-1" in os.listdir(tmp_path / "vc2" / "paths")              # without it, B takes a top-2 place


def test_missing_or_bad_flag_values_stop_with_a_message_not_a_traceback(tmp_path):
    import runs
    a = ["x", "--within", "1", "-2", "3", "4", "5", "6", "--top", "7"]
    assert runs.take(a, "--top") == 7 and runs.take(a, "--within", n=6) == [1, -2, 3, 4, 5, 6] and a == ["x"]
    assert runs.take(a, "--min-area", float, default=0.0) == 0.0
    for bad, msg in ((["--top"], "--top: give 1 number"), (["--top", "--jobs", "2"], "--top: give 1 number"), (["--within", "1", "2"], "(got 1 2)")):
        with pytest.raises(SystemExit, match=re.escape(msg)): runs.take(bad, bad[0], n=6 if bad[0] == "--within" else 1)
    _fake_run(str(tmp_path / "runA" / "shard-0"), 1, 500, [(64, 64), (64, 192)]); R = [str(tmp_path / "runA")]
    py = lambda *c: subprocess.run([sys.executable, os.path.join(HERE, c[0]), *c[1:]], capture_output=True, text=True)
    for c in (("stitch.py", str(tmp_path / "o1"), *R, "--top"), ("stitch.py", str(tmp_path / "o2"), *R, "--within", "1", "2", "3"),
              ("build_viewer.py", str(tmp_path / "o3"), "t", *R, "--min-area", "x"), ("build_viewer.py", str(tmp_path / "o4"), "t", *R, "--apart")):
        r = py(*c); assert r.returncode != 0 and "give" in r.stderr and "Traceback" not in r.stderr, (c, r.stderr)
    assert not any((tmp_path / f"o{i}").exists() for i in range(1, 5))
    r = py("build_viewer.py", str(tmp_path / "o5"), "t", *R, "--within", "0", "1", "0", "1", "0", "1")   # empty box: a message, not an assert
    assert r.returncode != 0 and "no usable patches" in r.stderr and "Traceback" not in r.stderr, r.stderr

def test_letterscore_maps_mode_names_bad_inputs(tmp_path):
    import letterscore
    np.save(tmp_path / "a.npy", np.zeros((50, 50), np.float32)); np.save(tmp_path / "b.npy", np.zeros((40, 50), np.float32))
    A, B = str(tmp_path / "a.npy"), str(tmp_path / "b.npy")
    for argv, msg in (([A, B, "--um", "30"], "maps differ in size"), ([A, str(tmp_path / "no.npy"), "--um", "30"], "cannot read"),
                      ([A, A, "--um", "0"], "above 0"), (["--dirs", str(tmp_path), "--um", "-5"], "above 0")):
        with pytest.raises(SystemExit, match=msg): letterscore.main(argv)
    letterscore.main([A, A, A, "--um", "30"])                                  # same-size maps still score

def test_small_tools_print_usage_on_missing_or_bad_arguments(tmp_path):
    py = lambda *c: subprocess.run([sys.executable, os.path.join(HERE, c[0]), *c[1:]], capture_output=True, text=True)
    for c, msg in ((("judge_whole.py",), "Usage: judge_whole.py"), (("sheet_whole.py", "x"), "Usage: sheet_whole.py"),
                   (("sheet_whole.py", "x", "-3", str(tmp_path / "o.png")), "give 1 or more"),     # -3 used to slice off the last 3
                   (("sheet_whole.py", "x", "y", str(tmp_path / "o.png")), "give a number"),
                   (("textscore.py",), "usage: textscore.py"), (("textscore.py", "r", "x"), "are numbers"), (("textscore.py", "r", "9", "-2"), "give 1 or more")):
        r = py(*c); assert r.returncode != 0 and msg in r.stderr and "Traceback" not in r.stderr, (c, r.stderr)
    assert not (tmp_path / "o.png").exists()

def test_missing_arguments_or_unknown_options_print_usage_and_write_nothing(tmp_path):
    _fake_run(str(tmp_path / "runA" / "shard-0"), 1, 500, [(64, 64), (64, 192)]); R = [str(tmp_path / "runA")]
    py = lambda *c: subprocess.run([sys.executable, os.path.join(HERE, c[0]), *c[1:]], capture_output=True, text=True)
    for c, msg in ((("stitch.py",), "usage: stitch.py"), (("stitch.py", str(tmp_path / "o1")), "usage: stitch.py"),   # no run: used to make an empty o1
                   (("stitch.py", str(tmp_path / "o2"), *R, "--topp", "3"), "unknown option --topp"),
                   (("build_viewer.py",), "usage: build_viewer.py"), (("build_viewer.py", str(tmp_path / "o3"), "t"), "usage: build_viewer.py"),
                   (("build_viewer.py", str(tmp_path / "o4"), "t", *R, "--ful", "2"), "unknown option --ful")):
        r = py(*c); assert r.returncode != 0 and msg in r.stderr and "Traceback" not in r.stderr, (c, r.stderr)
    assert not any((tmp_path / f"o{i}").exists() for i in range(1, 5))
    subprocess.check_call([sys.executable, os.path.join(HERE, "build_viewer.py"), str(tmp_path / "v"), "t", *R, "--full", "0"])   # still builds

def test_negative_counts_are_refused_before_anything_is_written(tmp_path):
    # A negative -n / --top / --full sliced the best-first list from its end (all patches but the last N), silently.
    for run, z0 in (("runA", 500), ("runB", 900)):
        _fake_run(str(tmp_path / run / "shard-0"), 1, z0, [(64, 64), (64, 192), (192, 64)])
    R = [str(tmp_path / r) for r in ("runA", "runB")]; py = lambda *c: subprocess.run([sys.executable, os.path.join(HERE, c[0]), *c[1:]], capture_output=True, text=True)
    for c in (("prospect.py", "rank", *R, "-n", "-1"), ("vc_export.py", str(tmp_path / "o1"), *R, "-n", "-1"), ("vc_export.py", str(tmp_path / "o2"), *R, "--every", "0"),
              ("stitch.py", str(tmp_path / "o3"), *R, "--top", "-2"), ("build_viewer.py", str(tmp_path / "o4"), "t", *R, "--full", "-1")):
        r = py(*c); assert r.returncode != 0 and "or more" in r.stderr and "Traceback" not in r.stderr, (c, r.stderr)
    assert not any((tmp_path / f"o{i}").exists() for i in range(1, 5))
    r = py("prospect.py", "rank", *R, "-n", "0"); assert r.returncode == 0 and "usable patches" in r.stdout, r.stderr      # 0: the summary only

def test_vc_export_and_viewer_jobs_give_the_same_hits(tmp_path):
    for run, z0 in (("runA", 500), ("runB", 520), ("runC", 900)):
        _fake_run(str(tmp_path / run / "shard-0"), 1, z0, [(64, 64), (64, 192), (192, 64), (192, 192)][:{"runA": 4, "runB": 3, "runC": 1}[run]])
    R = [str(tmp_path / r) for r in ("runA", "runB", "runC")]
    for j in ("1", "3"):
        subprocess.check_call([sys.executable, os.path.join(HERE, "vc_export.py"), str(tmp_path / f"vc{j}"), *R, "--m7", "S/m7.zarr", "-n", "2", "--jobs", j])
        subprocess.check_call([sys.executable, os.path.join(HERE, "prospect.py"), "viewer", *R, "--out", str(tmp_path / f"v{j}"), "--full", "0", "--jobs", j])
    assert sorted(os.listdir(tmp_path / "vc1" / "paths")) == sorted(os.listdir(tmp_path / "vc3" / "paths"))
    assert open(tmp_path / "v1" / "data.json").read() == open(tmp_path / "v3" / "data.json").read()
    for cmd in (["vc_export.py", str(tmp_path / "vc0"), *R, "--jobs", "-1"], ["build_viewer.py", str(tmp_path / "v0"), "t", *R, "--jobs", "-1"]):
        r = subprocess.run([sys.executable, os.path.join(HERE, cmd[0]), *cmd[1:]], capture_output=True, text=True)
        assert r.returncode != 0 and "1 or more" in r.stderr, r.stderr
    assert not (tmp_path / "vc0").exists() and not (tmp_path / "v0").exists()

def test_score_tifxyz_tiles_cover_a_sheet_once(tmp_path):
    # Tiles share an edge row/column, so their densified patches abut: together they cover the sheet exactly once.
    import score_tifxyz
    ok = np.ones((23, 31), bool); ok[:, 25:] = False                           # a ragged sheet edge
    W = score_tifxyz.tiles(ok.shape, 8, ok)
    cover = np.zeros((22 * 4, 30 * 4), int)                                   # densified at step 4
    for r0, r1, c0, c1 in W:
        assert r1 - r0 <= 12 and c1 - c0 <= 12
        cover[r0 * 4:(r1 - 1) * 4, c0 * 4:(c1 - 1) * 4] += 1
    assert (cover[:, :24 * 4] == 1).all()                                     # every cell of the valid part once
    assert all(ok[r0:r1, c0:c1].sum() >= 16 for r0, r1, c0, c1 in W)          # empty tiles beyond the edge skipped
    assert len(score_tifxyz.tiles((23, 31), 8)) == 3 * 4                       # short last strips merged


def test_score_tifxyz_loads_and_densifies_any_step(tmp_path):
    # A VC-style tifxyz: 20-voxel grid (scale 0.05) on the plane z = 300, two invalid nodes (-1 and z = 0).
    from export_tifxyz import write_tifxyz
    import score_tifxyz
    G0, G1 = 6, 9; ii, jj = np.mgrid[:G0, :G1]
    P = np.stack([np.full((G0, G1), 300.0), 1000 + 20.0 * ii, 2000 + 20.0 * jj], -1); ok = np.ones((G0, G1), bool)
    write_tifxyz(P, ok, str(tmp_path / "seg"), step=20.0)
    z = tifffile.imread(tmp_path / "seg" / "z.tif"); z[0, 0] = 0; tifffile.imwrite(tmp_path / "seg" / "z.tif", z)
    Q, qok, step = score_tifxyz.load_tifxyz(str(tmp_path / "seg"))
    assert step == pytest.approx(20.0) and Q.shape == (G0, G1, 3) and not qok[0, 0] and qok.sum() == G0 * G1 - 1
    D, valid, Nd = score_tifxyz.to_dense(Q, qok, step)
    assert D.shape == ((G0 - 1) * 20, (G1 - 1) * 20, 3)                          # rectangular grids work
    assert np.allclose(D[valid][:, 0], 300, atol=0.5) and abs(abs(Nd[valid][:, 0]).mean() - 1) < 1e-3
    Q2, ok2, _ = score_tifxyz.load_tifxyz(str(tmp_path / "seg"), crop=(1, 4, 2, 7))
    assert Q2.shape == (3, 5, 3) and ok2.all()
    assert isinstance(score_tifxyz._read(str(tmp_path / "seg"))[2], np.memmap)            # uncompressed: memory-mapped
    assert np.array_equal(score_tifxyz.valid_nodes(str(tmp_path / "seg"), rows=2), qok)   # row-block mask = whole mask
    assert np.array_equal(score_tifxyz.valid_nodes(str(tmp_path / "seg"), (1, 4, 2, 7)), ok2)
    for a in "xyz":                                                                       # compressed tifs still load
        tifffile.imwrite(tmp_path / "seg" / f"{a}.tif", tifffile.imread(tmp_path / "seg" / f"{a}.tif"), compression="zlib")
    score_tifxyz._read.cache_clear(); Q3, qok3, _ = score_tifxyz.load_tifxyz(str(tmp_path / "seg"))
    assert np.array_equal(Q3, Q) and np.array_equal(qok3, qok)



def test_score_tifxyz_resume_scores_only_missing_patches(tmp_path, monkeypatch, capsys):
    # A stub reader (no torch) that counts calls: a resumed run must redo only the patch whose score row is missing.
    import types
    from export_tifxyz import write_tifxyz
    import score_tifxyz
    calls = []
    stub = types.SimpleNamespace(load_reader=lambda *a: None,
                                 run_stack=lambda cm, st, **kw: calls.append(1) or st[8].astype(np.float32) / (510 if kw.get("reverse") else 255))
    monkeypatch.setitem(sys.modules, "reader", stub)
    vol, _ = sheet(); ct = write_zarr(str(tmp_path / "ct.zarr"), vol)
    G = 13; ii, jj = np.mgrid[:G, :G]
    P = np.stack([48 + 0.15 * (16 + 4.0 * ii - 48), 16 + 4.0 * ii, 16 + 4.0 * jj], -1)
    write_tifxyz(P, np.ones((G, G), bool), str(tmp_path / "seg"), step=4.0)
    out = str(tmp_path / "scan"); args = [str(tmp_path / "seg"), "--out", out, "--ct", ct, "--tile", "7", "--um", "8"]
    score_tifxyz.main(args); first = open(out + "/scores.tsv").readlines(); n = len(first) - 1
    assert n == 4 and len(calls) == 2 * n
    log = capsys.readouterr().out; assert "1 of 4 this run" in log and "4 of 4 this run, ~0 min left" in log   # progress and time left
    o2 = str(tmp_path / "chunked"); a2 = [x if x != out else o2 for x in args]; calls.clear()    # --limit: time-boxed chunks
    score_tifxyz.main(a2 + ["--limit", "3"]); assert len(open(o2 + "/scores.tsv").readlines()) == 4 and len(calls) == 6
    assert "1 patch(es) of this shard left" in capsys.readouterr().out
    score_tifxyz.main(a2 + ["--resume", "--limit", "3"]); assert len(calls) == 8
    cut = lambda L: sorted(r.split("\t")[:-1] for r in L[1:])                          # same rows as one full run (minus timing)
    assert cut(open(o2 + "/scores.tsv").readlines()) == cut(first)
    open(out + "/scores.tsv", "w").writelines(first[:-1])                    # cut off before the last patch's score
    calls.clear(); score_tifxyz.main(args + ["--resume"])
    again = open(out + "/scores.tsv").readlines()
    assert len(calls) == 2 and len(again) == len(first)
    assert [l.split("\t")[:13] for l in again] == [l.split("\t")[:13] for l in first]   # same rows, same values
    assert len(open(out + "/surfaces.tsv").readlines()) == n + 1
    calls.clear(); score_tifxyz.main(args + ["--resume"]); assert not calls      # nothing left to do
    import runs, build_viewer                                                    # rank and viewer name each tile's tifxyz window
    P = runs.patches([out]); assert len(P) == n and all(p["src"].startswith("seg rows ") for p in P)
    cut = sorted(p["area"] for p in P)[1]                                          # --min-area drops the smaller patches
    assert [p["id"] for p in runs.patches([out], min_area=cut)] == [p["id"] for p in P if p["area"] >= cut] and len(runs.patches([out], min_area=1e9)) == 0
    runs.write_tsv(P, str(tmp_path / "ranked.tsv")); import csv
    T = list(csv.DictReader(open(tmp_path / "ranked.tsv"), delimiter="\t"))
    assert [t["id"] for t in T] == [p["id"] for p in P] and [int(t["rank"]) for t in T] == list(range(1, n + 1))
    assert all(os.path.exists(t["png"]) and t["src"] == p["src"] for t, p in zip(T, P))
    runs.write_tsv(P, str(tmp_path / "ranked_l.tsv"), with_letters=True)          # letterscore columns on request
    TL = list(csv.DictReader(open(tmp_path / "ranked_l.tsv"), delimiter="\t"))
    assert [t["id"] for t in TL] == [t["id"] for t in T] and all(t["letters"] in ("True", "False") and t["fails"] for t in TL)
    assert all(t["fails"] == "-" if t["letters"] == "True" else t["fails"] != "-" for t in TL)
    assert all(float(t["letter_score"]) >= 0 for t in TL) and "letters" not in T[0]
    build_viewer.main([str(tmp_path / "view"), "t", out])
    D = json.load(open(tmp_path / "view" / "data.json")); assert {p["src"] for p in D["patches"]} == {p["src"] for p in P}
    with pytest.raises(SystemExit, match="no usable"):                       # viewer honours --min-area too
        build_viewer.main([str(tmp_path / "view_min"), "t", out, "--min-area", str(max(p["area"] for p in P) * 1.01)])
    assert all(len(p["full"]) == 2 and (tmp_path / "view" / p["full"][0]).exists() for p in D["patches"])   # full-size maps copied
    build_viewer.main([str(tmp_path / "view2"), "t", out, "--full", "1"])
    D = json.load(open(tmp_path / "view2" / "data.json")); assert [len(p["full"]) for p in D["patches"]] == [2] + [0] * (n - 1)
    assert len(os.listdir(tmp_path / "view2" / "full")) == 2
    with pytest.raises(SystemExit):                                              # a different tiling is refused
        score_tifxyz.main(args[:-3] + ["5", "--um", "8", "--resume"])
    rows = {}                                                                    # two shards: every patch once, same values
    for k in (0, 1):
        calls.clear(); score_tifxyz.main(args[:2] + [out + f"-s{k}"] + args[3:] + ["--shard", f"{k}/2"])
        got = [l.split("\t") for l in open(out + f"-s{k}/scores.tsv").readlines()[1:]]
        assert len(calls) == 2 * len(got) and all(int(r[0]) % 2 == k for r in got)
        rows.update({r[0]: r[:13] for r in got})
    assert rows == {l.split("\t")[0]: l.split("\t")[:13] for l in first[1:]}
    R, Gs = runs.status([out + "-s0", out + "-s1"])                              # status: both shards complete
    assert [(r["done"], r["expected"], r["missing"]) for r in R] == [(2, 2, []), (2, 2, [])]
    assert len(Gs) == 1 and Gs[0]["jobs"] == n and Gs[0]["missing"] == []
    s1 = open(out + "-s1/scores.tsv").readlines(); open(out + "-s1/scores.tsv", "w").writelines(s1[:-1])   # shard 1 cut off
    R, Gs = runs.status([out + "-s0", out + "-s1"]); last = int(s1[-1].split("\t")[0])
    assert R[1]["missing"] == [last] and Gs[0]["missing"] == [last]
    R, Gs = runs.status([out + "-s0"])                                           # shard 1 forgotten: its ids are missing
    assert R[0]["missing"] == [] and Gs[0]["missing"] == [1, 3] and Gs[0]["have"] == [0]
    calls.clear(); stub.run_stack = lambda cm, st, **kw: calls.append(1) or st[8].astype(np.float32) / (510 if kw.get("reverse") else 255)
    far = np.stack([5048 + 0.15 * (16 + 4.0 * ii - 48), 16 + 4.0 * ii, 16 + 4.0 * jj], -1); write_tifxyz(far, np.ones((G, G), bool), str(tmp_path / "far"), step=4.0)   # a sheet off the scan
    score_tifxyz.main([str(tmp_path / "far"), "--out", out + "-far", "--ct", ct, "--tile", "7", "--um", "8"])
    rows_far = [l.split("\t") for l in open(out + "-far/scores.tsv").readlines()[1:]]
    assert not calls and len(rows_far) == n and all(r[4].strip() == "noct" for r in rows_far)   # skipped without a reader call
    assert runs.status([out + "-far"])[0][0]["missing"] == [] and runs.patches([out + "-far"]) == []
    assert runs.status([out + "-far"])[0][0]["kinds"] == {"noct": n} and runs.status([out + "-s0"])[0][0]["kinds"] == {"ok": R[0]["done"]}
    boom = {"n": 0}                                                              # a patch that throws does not end the run
    def flaky(cm, st, **kw):
        boom["n"] += 1
        if boom["n"] == 3: raise OSError("chunk fetch failed")
        return st[8].astype(np.float32) / (510 if kw.get("reverse") else 255)
    stub.run_stack = flaky; bad = out + "-flaky"
    with pytest.raises(SystemExit, match="1 patch"):
        score_tifxyz.main(args[:2] + [bad] + args[3:])
    got = {l.split("\t")[0] for l in open(bad + "/scores.tsv").readlines()[1:]}
    assert got == {"0", "2", "3"} and runs.status([bad])[0][0]["missing"] == [1]
    score_tifxyz.main(args[:2] + [bad] + args[3:] + ["--resume"])                # --resume retries only the failed one
    assert [l.split("\t")[:13] for l in sorted(open(bad + "/scores.tsv").readlines()[1:])] == [l.split("\t")[:13] for l in sorted(first[1:])]
    keep = open(out + "/scores.tsv").read()                                      # a mistyped option leaves a finished run alone
    for extra in (["--shard", "2/2"], ["--shard", "x"], ["--limit", "0"]):
        with pytest.raises(SystemExit): score_tifxyz.main(args + extra)
        assert open(out + "/scores.tsv").read() == keep
    calls.clear()                                                                # a mistyped surface path: named, nothing read or written
    with pytest.raises(SystemExit, match="segX.*x.tif is missing"): score_tifxyz.main([str(tmp_path / "segX")] + args[1:])
    assert open(out + "/scores.tsv").read() == keep and not calls

def test_letterscore_passes_a_row_and_rejects_haze_blobs_bars(tmp_path, capsys):
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    import letterscore
    um, N = 16.0, 1300; px = lambda mm: int(mm * 1000 / um)
    strokes = [[(0, 1, .5, 0), (.5, 0, 1, 1), (.2, .6, .8, .6)], [(0, 0, 0, 1), (0, 0, 1, 0), (1, 0, 1, 1)], [(0, 0, 1, 0), (.5, 0, .5, 1)],
               [(0, 0, 0, 1), (0, 0, .9, 0), (0, .5, .7, .5), (0, 1, .9, 1)], [(0, 0, 1, 1), (1, 0, 0, 1)]]
    def glyphs(spots):
        im = Image.new("F", (N, N), 0); d = ImageDraw.Draw(im); H = px(3.2)
        for k, (y, x) in enumerate(spots):
            for a, b, c, e in strokes[k % 5]:
                d.line([(px(x) + a * H * .8, px(y) + b * H), (px(x) + c * H * .8, px(y) + e * H)], fill=0.95, width=25)
        return np.asarray(im, np.float32)
    z = np.zeros((N, N), np.float32); yy, xx = np.mgrid[:N, :N]
    row = glyphs([(3, 1 + 4 * k) for k in range(5)])
    ok = letterscore.score_maps(row, z, None, um)
    assert ok["letters"] and ok["row"] == 5 and ok["form_share"] > 0.9 and ok["halo"] < 0.05
    fog = np.maximum(row, np.float32(0.5))                                                 # same strokes standing in half-confident haze
    hz = letterscore.score_maps(fog, z, None, um)
    assert hz["row"] == 5 and hz["halo"] > 0.9 and not hz["letters"] and hz["score"] < 0.1 * ok["score"]
    assert ok["fails"] == "-" and hz["fails"] == "halo"                                     # says which rule failed
    assert "two-sided" in letterscore.score_maps(row, row, None, um)["fails"]              # two-sided
    haze = np.clip(ndi.gaussian_filter(np.random.default_rng(0).normal(0, 1, (N, N)), 20) * 25 + 0.5, 0, 1).astype(np.float32)
    assert not letterscore.score_maps(haze, z, None, um)["letters"]
    blobs = np.zeros_like(z); bars = np.zeros_like(z)
    for k in range(5):
        blobs[(yy - px(4.5)) ** 2 + (xx - px(2.5 + 4 * k)) ** 2 < px(1.5) ** 2] = 0.95
        bars[px(3):px(7.5), px(2 + 4 * k):px(2 + 4 * k) + 30] = 0.95
    assert not letterscore.score_maps(blobs, z, None, um)["letters"]
    assert not letterscore.score_maps(bars, z, None, um)["letters"]
    scattered = glyphs([(1, 1), (6, 8), (2, 13), (7, 1.5), (5, 4.2)])
    assert not letterscore.score_maps(scattered, z, None, um)["letters"]
    np.save(tmp_path / "prob_v3_fwd.npy", z); np.save(tmp_path / "prob_v3_rev.npy", row)       # ink on the rev face
    r = letterscore.score_dir(str(tmp_path), um)
    assert r["face"] == "rev" and r["letters"]
    (tmp_path / "empty").mkdir()                                                          # a broken folder in a batch
    with pytest.raises(SystemExit, match="1 folder"): letterscore.main(["--dirs", str(tmp_path / "empty"), str(tmp_path), "--um", str(um)])
    out = capsys.readouterr()
    assert "skipped" in out.err and out.out.splitlines()[1].startswith(tmp_path.name + "\tTrue")
    for s in ("a", "b"):                                                                  # same folder name under two runs
        (tmp_path / s / "w").mkdir(parents=True)
        for f in ("prob_v3_fwd.npy", "prob_v3_rev.npy"): (tmp_path / s / "w" / f).write_bytes((tmp_path / f).read_bytes())
    letterscore.main(["--dirs", str(tmp_path / "a" / "w"), str(tmp_path / "b" / "w") + "/", "--um", str(um)])
    assert sorted(l.split("\t")[0] for l in capsys.readouterr().out.splitlines()[1:]) == ["a/w", "b/w"]
    (tmp_path / "runs").mkdir(); os.rename(tmp_path / "a", tmp_path / "runs" / "a"); os.rename(tmp_path / "b", tmp_path / "runs" / "b")
    letterscore.main(["--dirs", str(tmp_path / "runs"), "--um", str(um)])                # a parent folder ranks every follow-up under it
    assert sorted(l.split("\t")[0] for l in capsys.readouterr().out.splitlines()[1:]) == ["a/w", "b/w"]
    letterscore.main(["--dirs", str(tmp_path / "runs"), "--um", str(um)]); one = capsys.readouterr().out
    letterscore.main(["--dirs", str(tmp_path / "runs"), "--um", str(um), "--jobs", "2"])  # parallel gives the same table
    assert capsys.readouterr().out == one
    letterscore.main(["--dirs", str(tmp_path / "runs"), "--um", str(um), "--jobs", "0"])  # 0 = one per CPU core
    assert capsys.readouterr().out == one
    with pytest.raises(SystemExit, match="1 or more"): letterscore.main(["--dirs", str(tmp_path / "runs"), "--um", str(um), "--jobs", "-1"])


def test_bad_shard_exits_before_any_file_is_written(tmp_path):
    import runs, subprocess
    assert runs.shard("1/4") == (1, 4) and runs.shard("0/1") == (0, 1)
    for bad in ("2/2", "-1/3", "x", "1/2/3", "3"):
        with pytest.raises(SystemExit, match="--shard"): runs.shard(bad)
    out = tmp_path / "run"; out.mkdir(); (out / "run.json").write_text('{"keep": 1}')    # a scan run already in this folder
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "scan", "--ct", "c", "--m7", "m", "--box", "0", "1", "0", "1", "0", "1",
                        "--out", str(out), "--shard", "2/2"], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode != 0 and "--shard 2/2" in r.stderr
    assert (out / "run.json").read_text() == '{"keep": 1}' and sorted(os.listdir(out)) == ["run.json"]


def test_rank_and_status_name_a_folder_that_is_not_a_run(tmp_path):
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__)); pr = os.path.join(here, "prospect.py")
    ok = tmp_path / "run"; ok.mkdir()
    (ok / "scores.tsv").write_text("id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n")
    typo = str(tmp_path / "rnu")
    for cmd in ("rank", "status"):
        r = subprocess.run([sys.executable, pr, cmd, typo], capture_output=True, text=True)
        assert r.returncode != 0 and "rnu" in r.stderr and "not a scan run" in r.stderr      # only a typo: stop
        r = subprocess.run([sys.executable, pr, cmd, str(ok), typo], capture_output=True, text=True)
        assert r.returncode == 0 and "rnu" in r.stderr                                       # a typo among real runs: named, rest read
    for cmd in ("viewer", "stitch"):                                                         # same for the commands that write
        r = subprocess.run([sys.executable, pr, cmd, typo, "--out", str(tmp_path / ("o-" + cmd))], capture_output=True, text=True)
        assert r.returncode != 0 and "not a scan run" in r.stderr and "Traceback" not in r.stderr and not (tmp_path / ("o-" + cmd)).exists()
    for script in ("build_viewer.py", "vc_export.py", "stitch.py"):                          # and the scripts run directly
        out = str(tmp_path / ("d-" + script)); args = [out, "t", typo] if script == "build_viewer.py" else [out, typo]
        r = subprocess.run([sys.executable, os.path.join(here, script)] + args, capture_output=True, text=True)
        assert r.returncode != 0 and "rnu" in r.stderr and "not a scan run" in r.stderr and "Traceback" not in r.stderr and not os.path.exists(out)


def test_patches_rescore_only_changed_faces(tmp_path, monkeypatch):
    # A long-lived caller (the app) re-reads a run while it is written: unchanged patches are not rescored.
    import runs, textscore
    d = str(tmp_path / "run")
    for pid in (1, 2, 3): _fake_run(d, pid, 100 + pid, [(64, 64), (64, 192), (192, 64), (192, 192)][:pid + 1])
    real, n = textscore.score, []
    monkeypatch.setattr(textscore, "score", lambda *a: n.append(a[0]) or real(*a))
    first = runs.patches([d]); assert len(n) == 3
    assert runs.patches([d]) == first and len(n) == 3                              # nothing changed: no rescoring
    f = os.path.join(d, "p0002_a.png"); st = os.stat(f); os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert runs.patches([d]) == first and n[3:] == [f]                             # one face rewritten: only that patch
    import letterscore
    real_l, m = letterscore.score_maps, []
    monkeypatch.setattr(letterscore, "score_maps", lambda *a, **k: m.append(1) or real_l(*a, **k))
    L1 = [runs.letters(p) for p in first]; assert len(m) == 3
    L1[0]["score"] = -1                                                            # callers get their own copy
    assert [runs.letters(p) for p in first] != L1 and len(m) == 3                  # letterscore remembered too
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * 10**9)); [runs.letters(p) for p in first]; assert len(m) == 4


def test_bad_box_or_spacing_exits_before_any_file_is_written(tmp_path):
    import runs, subprocess
    assert [list(r) for r in runs.lattice([0, 500, 0, 250, 100, 400], 250)] == [[125, 375], [125], [225]]
    for box, s, msg in (([0, 500, 0, 500, 400, 100], 250, "--box x"), ([0, 100, 0, 500, 0, 500], 250, "narrower"), ([0, 9, 0, 9, 0, 9], 0, "--spacing")):
        with pytest.raises(SystemExit, match=msg): runs.lattice(box, s)
    here = os.path.dirname(os.path.abspath(__file__))
    for script, extra in (("prospect.py", ["scan"]),):      # scan.py itself needs torch, which CI lacks; it builds seeds with runs.lattice
        out = tmp_path / script; out.mkdir(); (out / "run.json").write_text('{"keep": 1}')
        r = subprocess.run([sys.executable, os.path.join(here, script), *extra, "--ct", "c", "--m7", "m", "--box", "0", "100", "0", "500", "0", "500",
                            "--out", str(out)], capture_output=True, text=True, cwd=str(tmp_path))
        assert r.returncode != 0 and "narrower than half of --spacing 250" in r.stderr, r.stderr
        assert sorted(os.listdir(out)) == ["run.json"] and (out / "run.json").read_text() == '{"keep": 1}'


def test_near_pairs_match_the_double_loop_stitch_used():
    rng = np.random.default_rng(3); C = rng.uniform(0, 4000, (400, 3)); R = rng.choice([500.0, 800.0, 1500.0], 400)
    brute = [(x, y) for x in range(len(C)) for y in range(x + 1, len(C)) if not np.linalg.norm(C[x] - C[y]) > R[x]]
    assert runs.near_pairs(C, R) == brute and len(brute) > 100
    assert runs.near_pairs(C[:1], R[:1]) == [] and runs.near_pairs([], []) == []


def test_viewer_atlas_splits_into_pages_under_the_jpeg_limit(tmp_path, monkeypatch):
    import runs, build_viewer
    from PIL import Image
    P = []
    for i in range(13):                                                          # 13 patches: 3 rows of 6
        b = str(tmp_path / f"p{i}"); ok = np.ones((4, 4), bool)
        np.savez(b + ".npz", P=np.full((4, 4, 3), 10.0 * i), ok=ok, n0=np.array([1.0, 0, 0]))
        for k, s in enumerate("ab"): Image.new("L", (64, 64), 10 * i + 5 * k).save(f"{b}_{s}.png")
        P.append(dict(base=b, id=f"p{i}", seed=[0, 0, 0], tracked=1.0, area=1.0, fa=0.1, fb=0.1, ts=0.01, side="a", um=7.91))
    monkeypatch.setattr(runs, "patches", lambda d, min_area=0, box=None, jobs=1: P); monkeypatch.setattr(runs, "check_runs", lambda d: None)
    monkeypatch.setattr(build_viewer, "ATLAS_ROWS", 2)
    build_viewer.main([str(tmp_path / "v"), "t", "x", "--full", "0"])
    D = json.load(open(tmp_path / "v" / "data.json")); assert D["atlas_rows"] == 2 and len(D["patches"]) == 13
    A = [np.asarray(Image.open(tmp_path / "v" / f)) for f in ("atlas.jpg", "atlas-1.jpg")]
    assert [a.shape for a in A] == [(512, 3072), (256, 3072)] and not (tmp_path / "v" / "atlas-2.jpg").exists()
    for i in range(13):                                                          # the tile the page code reads is patch i's
        a = A[i // 6 // 2]; y, x = (i // 6 % 2) * 256, (i % 6) * 512
        for k in (0, 1): assert abs(float(a[y + 64:y + 192, x + k * 256 + 64:x + k * 256 + 192].mean()) - (10 * i + 5 * k)) < 2


def test_a_row_cut_off_mid_write_is_redone_not_counted_or_glued_to_the_next(tmp_path):
    import runs
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    ok = lambda i: "\t".join([str(i), "1", "2", "3", "ok"] + ["0.5000"] * 9) + "\n"
    d = tmp_path / "run"; d.mkdir(); tsv = str(d / "scores.tsv")
    assert runs.resume_tsv(tsv, H) == set() and open(tsv).read() == H              # a new run gets the header
    open(tsv, "w").write(H + ok(0) + "1\t1\t2\tno_sheet\n" + ok(2)[:20])           # job killed while writing row 2
    assert {r["id"] for r in runs.scores(str(d))} == {"0", "1"}                     # readers skip the cut row
    json.dump(dict(box=[0, 300, 0, 100, 0, 100], spacing=100), open(d / "run.json", "w"))
    R, _ = runs.status([str(d)]); assert R[0]["missing"] == [2]                     # status: patch 2 not done
    assert runs.resume_tsv(tsv, H) == {0, 1} and open(tsv).read() == H + ok(0) + "1\t1\t2\tno_sheet\n"
    open(tsv, "a").write(ok(2)); assert [r["id"] for r in runs.scores(str(d))] == ["0", "1", "2"]   # the redo lands on its own line
    assert runs.resume_tsv(tsv, H) == {0, 1, 2}                                     # a whole file is left as it is


def test_live_demo_page_is_the_current_viewer():
    # demo/ is the public Pages demo; its page must be viewer/index.html as build_viewer.py copies it, or the demo
    # quietly lags the viewer (it had lost the full-size links, atlas pages and arrow-key browsing).
    assert open(os.path.join(HERE, "demo", "index.html")).read() == open(os.path.join(HERE, "viewer", "index.html")).read()


def test_status_estimates_the_set_time_left_with_shards_side_by_side(tmp_path):
    import runs
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    ok = lambda i: "\t".join([str(i), "1", "2", "3", "ok"] + ["0.5000"] * 8 + ["100.0"]) + "\n"
    D = []
    for k, ids in ((0, (0, 3)), (1, (1,))):                                      # 9 tiles in 3 shards; shard 2 never started
        d = tmp_path / f"s{k}"; d.mkdir(); D.append(str(d))
        json.dump(dict(surfaces=["sheet"], tile=8, jobs=9, shard=f"{k}/3"), open(d / "run.json", "w"))
        open(d / "scores.tsv", "w").write(H + "".join(ok(i) for i in ids))
    _, G = runs.status(D); g = G[0]
    assert g["missing"] == [2, 4, 5, 6, 7, 8] and abs(g["left_s"] - 300.0) < 1e-9     # shard 2 has 3 left at 100 s each
    out = subprocess.run([sys.executable, os.path.join(HERE, "prospect.py"), "status", *D], capture_output=True, text=True)
    assert "no folder for shard(s) 2; about 5 min left with the shards side by side" in out.stdout, out.stdout

def test_status_estimates_time_left_from_the_folder_pace(tmp_path):
    import runs
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    ok = lambda i, s: "\t".join([str(i), "1", "2", "3", "ok"] + ["0.5000"] * 8 + [f"{s:.4f}"]) + "\n"
    d = tmp_path / "run"; d.mkdir()
    json.dump(dict(box=[0, 500, 0, 100, 0, 100], spacing=100), open(d / "run.json", "w"))   # 5 seeds
    open(d / "scores.tsv", "w").write(H + ok(0, 100) + "1\t1\t2\t3\tno_sheet\n" + ok(2, 200))  # 300 s over 3 rows
    R, _ = runs.status([str(d)]); r = R[0]
    assert (r["done"], r["expected"], r["missing"], r["secs"]) == (3, 5, [3, 4], 300.0) and abs(r["left_s"] - 200.0) < 1e-9
    open(d / "scores.tsv", "a").write(ok(3, 50) + ok(4, 50)); assert runs.status([str(d)])[0][0]["left_s"] is None   # complete
    out = subprocess.run([sys.executable, os.path.join(HERE, "prospect.py"), "status", str(d)], capture_output=True, text=True)
    assert "complete" in out.stdout and "left" not in out.stdout
    open(d / "scores.tsv", "w").write(H + ok(0, 7200) + ok(1, 7200))                         # 2 h a patch, 3 to go
    out = subprocess.run([sys.executable, os.path.join(HERE, "prospect.py"), "status", str(d)], capture_output=True, text=True)
    assert "about 6.0 h left" in out.stdout, out.stdout
    json.dump(dict(box=[0, 10, 0, 100, 0, 100], spacing=100), open(d / "run.json", "w"))    # a box scan.py refuses
    r = runs.status([str(d)])[0][0]; assert r["expected"] is None and r["left_s"] is None

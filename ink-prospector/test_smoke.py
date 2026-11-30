"""Smoke tests for the Ink Prospector tool. No network. Run from this folder: python -m pytest -q
"""
import csv, json, os
import numpy as np
import pytest
from PIL import Image
import textscore
import runs

SIZE = 256


def blank():
    # Dim, filled background: side() measures ink inside the valid area (the image minus a 0.35 mm edge), so an
    # all-zero image has no valid area and no ink at all.
    return np.full((SIZE, SIZE), 50, np.uint8)


def blobs(centres):
    # 60 px squares (about 2 mm at 34.56 um per px) are inside side()'s 0.3 to 6 mm structure range.
    img = blank()
    for (cy, cx) in centres:
        img[cy - 30:cy + 30, cx - 30:cx + 30] = 255
    return img


def save(path, arr):
    Image.fromarray(arr).save(path)


def test_score_sign_follows_face(tmp_path):
    # Face with several bright 20 px blobs versus a blank face.
    a = str(tmp_path / "a.png"); b = str(tmp_path / "b.png")
    save(a, blobs([(64, 64), (64, 192), (192, 64), (192, 192)]))
    save(b, blank())
    s, ta, tb = textscore.score(a, b, 8.64)
    assert s > 0, (s, ta, tb)  # positive when face a carries ink
    s2, _, _ = textscore.score(b, a, 8.64)
    assert s2 < 0, s2


def _write_patch(folder, pid, img_a, img_b):
    save(os.path.join(folder, f"p{pid:04d}_a.png"), img_a)
    save(os.path.join(folder, f"p{pid:04d}_b.png"), img_b)


def test_patches_best_first(tmp_path):
    folder = str(tmp_path / "scan")
    os.makedirs(folder)
    strong_a = blobs([(64, 64), (64, 192), (192, 64), (192, 192)])
    weak_a = blobs([(128, 128)])
    _write_patch(folder, 1, weak_a, blank())    # listed first in the file, weaker
    _write_patch(folder, 2, strong_a, blank())  # listed second, stronger
    with open(os.path.join(folder, "scores.tsv"), "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "seed_z", "seed_y", "seed_x", "status", "tracked", "area_cm2", "frac_a", "frac_b"])
        w.writerow([1, 10000, 3000, 5000, "ok", "0.9", "0.5", "0.20", "0.01"])
        w.writerow([2, 10100, 3000, 5100, "ok", "0.9", "0.5", "0.20", "0.01"])
    rows = runs.patches([folder], um=8.64)
    assert [r["id"] for r in rows] == [f"{os.path.basename(folder)}-2", f"{os.path.basename(folder)}-1"], [r["id"] for r in rows]
    assert rows[0]["ts"] >= rows[1]["ts"]
    assert rows[0]["side"] == "a" and rows[0]["seed"] == [10100, 3000, 5100]


def test_release_notes_cut_one_version_from_the_changelog(tmp_path):
    import release_notes, pytest
    text = "# Log\n\n## Unreleased\n\n## 0.2.0 (d)\n- b\n\n## 0.1.0 (d)\n- a\n"
    wrapped = "Intro that\nwraps.\n\n### Part\n- one\n  two\n- three\n"
    assert release_notes.unwrap(wrapped) == "Intro that wraps.\n\n### Part\n- one two\n- three\n"
    assert release_notes.notes(text, "0.2.0") == "- b\n" and release_notes.notes(text, "0.1.0") == "- a\n"
    for v in ("0.3.0", "Unreleased", "0.1"):
        with pytest.raises(SystemExit): release_notes.notes(text, v)
    here = os.path.dirname(os.path.abspath(__file__))                              # the real changelog has every tagged version
    assert "## 0.1.0" in open(os.path.join(here, "CHANGELOG.md")).read() and release_notes.notes(open(os.path.join(here, "CHANGELOG.md")).read(), "0.1.0")


def test_version_is_the_newest_release_plus_dev_for_later_changes(tmp_path):
    import release_notes, subprocess, sys
    assert release_notes.version("## Unreleased\n\n## 0.2.0 (d)\n- b\n## 0.1.0 (d)\n- a\n") == "0.2.0"
    assert release_notes.version("## Unreleased\n\n- new\n\n## 0.2.0 (d)\n- b\n") == "0.2.0+dev"
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("ink-prospector 0.")
    import shutil; d = os.path.join(str(tmp_path), "code"); os.makedirs(d)           # a code/ copy with only the .py files
    for f in os.listdir(here):
        if f.endswith(".py"): shutil.copy(os.path.join(here, f), d)
    out = subprocess.run([sys.executable, os.path.join(d, "prospect.py"), "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "version unknown" in out.stdout


def test_textscore_cli_reads_a_one_shard_scan_and_refuses_a_typo(tmp_path):
    # The CLI used to walk only shard-*/ folders, so a one-shard scan (or a score_tifxyz folder) printed nothing.
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, (fa, fb) in enumerate([(blobs([(64, 64), (192, 192)]), blank()), (blank(), blobs([(64, 64), (64, 192), (192, 64), (192, 192)]))]):
        save(str(d / f"p{i:04d}_a.png"), fa); save(str(d / f"p{i:04d}_b.png"), fb)
        rows.append(f"{i}\t{10 + i}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows) + "2\t1\t2")                    # and a row cut off mid-write
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "textscore.py"), str(d), "8.64", "5", str(tmp_path / "s.png")], capture_output=True, text=True)
    L = r.stdout.splitlines(); assert r.returncode == 0 and len(L) == 2, r.stdout + r.stderr
    assert L[0].split()[2:6] == ["scan", "p1", "side", "b"] and L[1].split()[3:6] == ["p0", "side", "a"]   # more ink first, right face
    assert L[0].split()[-3:] == ["11", "20", "30"] and Image.open(tmp_path / "s.png").size == (6 * 256, 256)
    r = subprocess.run([sys.executable, os.path.join(here, "textscore.py"), str(tmp_path / "nope"), "8.64"], capture_output=True, text=True)
    assert r.returncode != 0 and "not a scan run" in r.stderr


def test_rank_within_keeps_only_seeds_in_the_box(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, z in enumerate((100, 500, 900)):                                       # three patches, seeds at z 100, 500, 900
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)][: 1 + i % 2])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{z}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    assert [p["seed"][0] for p in runs.within(runs.patches([str(d)]), [400, 1000, 0, 100, 0, 100])] in ([500, 900], [900, 500])
    assert runs.within(runs.patches([str(d)]), [100, 500, 20, 21, 30, 31])[0]["seed"][0] == 100   # low edge in, high edge out
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "rank", str(d), "--within", "400", "600", "0", "100", "0", "100",
                        "--tsv", str(tmp_path / "t.tsv")], capture_output=True, text=True)
    assert r.returncode == 0 and "1 usable patches with seeds in the --within box (of 3)" in r.stdout, r.stdout + r.stderr
    T = list(csv.DictReader(open(tmp_path / "t.tsv"), delimiter="\t")); assert len(T) == 1 and T[0]["seed_z"] == "500"


def test_viewer_within_shows_only_seeds_in_the_box(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, z in enumerate((100, 500, 900)):
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)][: 1 + i % 2])); save(str(d / f"p{i:04d}_b.png"), blank())
        np.savez(str(d / f"p{i:04d}.npz"), P=np.full((4, 4, 3), float(z)), ok=np.ones((4, 4), bool), n0=np.array([1.0, 0, 0]))
        rows.append(f"{i}\t{z}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    here = os.path.dirname(os.path.abspath(__file__)); v = tmp_path / "v"
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "viewer", str(d), "--out", str(v), "--full", "0",
                        "--within", "400", "1000", "0", "100", "0", "100"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    D = json.load(open(v / "data.json")); assert sorted(p["seed"][0] for p in D["patches"]) == [500, 900], D["patches"]
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "viewer", str(d), "--out", str(tmp_path / "w"), "--full", "0",
                        "--within", "0", "50", "0", "100", "0", "100"], capture_output=True, text=True)
    assert r.returncode != 0 and "with seeds in the --within box" in r.stderr



def test_within_box_with_a_swapped_pair_is_refused_not_empty(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    save(str(d / "p0000_a.png"), blobs([(64, 64)])); save(str(d / "p0000_b.png"), blank())
    (d / "scores.tsv").write_text(H + "0\t500\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "rank", str(d), "--within", "1000", "400", "0", "100", "0", "100"], capture_output=True, text=True)
    assert r.returncode != 0 and "each low edge below its high edge" in r.stderr, r.stdout + r.stderr
    assert len(runs.within(runs.patches([str(d)]), [400, 1000, 0, 100, 0, 100])) == 1



def test_unknown_scroll_names_the_close_match_and_the_known_ones(tmp_path):
    import subprocess, sys
    reg = {"_comment": "x", "PHerc0306B": {}, "PHerc0343": {}}
    m = runs.unknown_scroll("pherc0306b", reg); assert "did you mean PHerc0306B?" in m and "_comment" not in m
    assert "did you mean" not in runs.unknown_scroll("zzz", reg) and "Known: PHerc0306B, PHerc0343" in runs.unknown_scroll("zzz", reg)
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "spread", "--scroll", "pherc0306b", "--seed", "1", "2", "3",
                        "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode != 0 and "did you mean PHerc0306B?" in r.stderr and "or pass --ct and --m7" in r.stderr, r.stderr



def test_rank_apart_lists_one_patch_per_spot(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, (z, nb) in enumerate(((100, 2), (130, 1), (900, 1))):                     # two tiles of one spot, one far away
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)][:nb])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{z}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    P = runs.patches([str(d)])
    assert [p["seed"][0] for p in runs.apart(P, 50)] == [p["seed"][0] for p in P if p["seed"][0] != 130]   # the weaker 130 drops
    assert len(runs.apart(P, 10)) == 3
    with pytest.raises(SystemExit): runs.apart(P, 0)                      # 0 would keep every tile: refused, not ignored
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "rank", str(d), "--apart", "50"], capture_output=True, text=True)
    assert r.returncode == 0 and "3 usable patches, 2 of them at least 50 voxels apart" in r.stdout, r.stdout + r.stderr


def test_viewer_apart_shows_one_patch_per_spot(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, z in enumerate((500, 520, 900)):                                # 500 and 520: neighbouring tiles of one spot
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)])); save(str(d / f"p{i:04d}_b.png"), blank())
        np.savez(str(d / f"p{i:04d}.npz"), P=np.full((4, 4, 3), float(z)), ok=np.ones((4, 4), bool), n0=np.array([1.0, 0, 0]))
        rows.append(f"{i}\t{z}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    here = os.path.dirname(os.path.abspath(__file__)); v = tmp_path / "v"
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "viewer", str(d), "--out", str(v), "--full", "0", "--apart", "100"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    Z = sorted(p["seed"][0] for p in json.load(open(v / "data.json"))["patches"])
    assert len(Z) == 2 and Z[1] == 900 and Z[0] in (500, 520), Z


def test_apart_of_zero_or_below_is_refused_not_ignored(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    save(str(d / "p0000_a.png"), blobs([(64, 64)])); save(str(d / "p0000_b.png"), blank())
    np.savez(str(d / "p0000.npz"), P=np.full((4, 4, 3), 500.0), ok=np.ones((4, 4), bool), n0=np.array([1.0, 0, 0]))
    (d / "scores.tsv").write_text(H + "0\t500\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    here = os.path.dirname(os.path.abspath(__file__)); pp = os.path.join(here, "prospect.py")
    for cmd in (["rank", str(d), "--apart", "0"], ["rank", str(d), "--apart=-5"], ["rank", str(d), "--apart", "nan"],
                ["viewer", str(d), "--out", str(tmp_path / "v"), "--full", "0", "--apart", "0"]):
        r = subprocess.run([sys.executable, pp, *cmd], capture_output=True, text=True)
        assert r.returncode != 0 and "above 0" in r.stderr, (cmd, r.stdout + r.stderr)
    assert not (tmp_path / "v").exists()
    r = subprocess.run([sys.executable, pp, "rank", str(d), "--apart", "100"], capture_output=True, text=True)
    assert r.returncode == 0 and "1 of them at least 100 voxels apart" in r.stdout, r.stdout + r.stderr


def test_min_area_drops_slivers_before_their_maps_are_scored(tmp_path, monkeypatch):
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, area in enumerate((0.5, 0.01, 0.6, 0.02)):                    # two patches, two edge slivers
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{100 * i}\t20\t30\tok\t0.9\t{area}\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    scored, real = [], runs._score
    monkeypatch.setattr(runs, "_score", lambda base, u: scored.append(os.path.basename(base)) or real(base, u))
    P = runs.patches([str(d)], min_area=0.1)
    assert sorted(p["id"].split("-")[-1] for p in P) == ["0", "2"]
    assert sorted(scored) == ["p0000", "p0002"], scored                     # the slivers' maps were never read
    scored.clear(); assert len(runs.patches([str(d)])) == 4 and len(scored) == 4


def test_within_scores_only_the_patches_in_the_box(tmp_path, monkeypatch):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i, z in enumerate((100, 500, 900, 950)):
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192)])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{z}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    scored, real = [], runs._score
    monkeypatch.setattr(runs, "_score", lambda base, u: scored.append(os.path.basename(base)) or real(base, u))
    n = {}; P = runs.patches([str(d)], box=[400, 1000, 0, 100, 0, 100], counts=n)
    assert sorted(p["seed"][0] for p in P) == [500, 900, 950] and n["all"] == 4
    assert sorted(scored) == ["p0001", "p0002", "p0003"], scored              # the patch outside the box was never read
    assert [p["id"] for p in P] == [p["id"] for p in runs.within(runs.patches([str(d)]), [400, 1000, 0, 100, 0, 100])]
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "prospect.py"), "rank", str(d), "--within", "400", "1000", "0", "100", "0", "100"], capture_output=True, text=True)
    assert r.returncode == 0 and "3 usable patches with seeds in the --within box (of 4)" in r.stdout, r.stdout + r.stderr


def test_rank_jobs_scores_in_processes_with_the_same_list(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i in range(12):
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192), (64, 192)][: 1 + i % 3])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{100 * i}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    one = runs.patches([str(d)]); runs._TS.clear()
    many = runs.patches([str(d)], jobs=3)
    assert [(p["id"], p["ts"], p["ta"], p["tb"]) for p in many] == [(p["id"], p["ts"], p["ta"], p["tb"]) for p in one]
    here = os.path.dirname(os.path.abspath(__file__)); pp = os.path.join(here, "prospect.py")
    out = [subprocess.run([sys.executable, pp, "rank", str(d), *j], capture_output=True, text=True) for j in ([], ["--jobs", "3"])]
    assert out[0].returncode == 0 and out[0].stdout == out[1].stdout, out[1].stdout + out[1].stderr
    r = subprocess.run([sys.executable, pp, "rank", str(d), "--jobs", "0"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == out[0].stdout, r.stderr          # 0 = one process per CPU core, same list
    r = subprocess.run([sys.executable, pp, "rank", str(d), "--jobs", "-1"], capture_output=True, text=True)
    assert r.returncode != 0 and "1 or more" in r.stderr
    assert runs.check_jobs(0) == (os.cpu_count() or 1) and runs.check_jobs(3) == 3


def test_rank_output_paths_are_checked_before_scoring(tmp_path, monkeypatch):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    save(str(d / "p0000_a.png"), blobs([(64, 64)])); save(str(d / "p0000_b.png"), blank())
    (d / "scores.tsv").write_text(H + "0\t0\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    pp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prospect.py")
    for extra, msg in ((["--tsv", str(tmp_path / "no" / "x.tsv")], "does not exist"), (["--sheet", str(tmp_path / "no" / "x.png")], "does not exist"),
                       (["--sheet", str(tmp_path / "x.txt")], "image file name"), (["--letters"], "give --tsv FILE too")):
        r = subprocess.run([sys.executable, pp, "rank", str(d), *extra], capture_output=True, text=True)
        assert r.returncode != 0 and msg in r.stderr and "Traceback" not in r.stderr and "usable patches" not in r.stdout, (extra, r.stderr)   # before scoring
    r = subprocess.run([sys.executable, pp, "rank", str(d), "--sheet", str(tmp_path / "s.jpg")], capture_output=True, text=True)
    assert r.returncode == 0 and (tmp_path / "s.jpg").exists(), r.stderr


def test_rank_letters_jobs_write_the_same_table(tmp_path):
    import subprocess, sys
    d = tmp_path / "scan"; d.mkdir()
    H = "id\tseed_z\tseed_y\tseed_x\tstatus\ttracked\tarea_cm2\tfrac_a\tfrac_b\tp995_a\tp995_b\tstroke_a\tstroke_b\tsecs\n"
    rows = []
    for i in range(9):
        save(str(d / f"p{i:04d}_a.png"), blobs([(64, 64), (192, 192), (64, 192)][: 1 + i % 3])); save(str(d / f"p{i:04d}_b.png"), blank())
        rows.append(f"{i}\t{100 * i}\t20\t30\tok\t0.9\t0.5\t0.1\t0.2\t1\t1\t0.01\t0.01\t5\n")
    (d / "scores.tsv").write_text(H + "".join(rows))
    P = runs.patches([str(d)])
    runs.write_tsv(P, str(tmp_path / "one.tsv"), with_letters=True); runs._LS.clear()
    runs.write_tsv(P, str(tmp_path / "many.tsv"), with_letters=True, jobs=3)
    assert open(tmp_path / "one.tsv").read() == open(tmp_path / "many.tsv").read()
    here = os.path.dirname(os.path.abspath(__file__)); pp = os.path.join(here, "prospect.py")
    for j in ("1", "3"):
        r = subprocess.run([sys.executable, pp, "rank", str(d), "--tsv", str(tmp_path / f"r{j}.tsv"), "--letters", "--jobs", j], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert open(tmp_path / "r1.tsv").read() == open(tmp_path / "r3.tsv").read()

# Ink Prospector changelog

Releases are tagged `ink-prospector-vX.Y.Z`; each tag covers this folder only. To cut one, move the
Unreleased notes under a new `## X.Y.Z (date)` heading and merge. Then run the "ink-prospector release" workflow on
main with version X.Y.Z (Actions tab, Run workflow), or push the tag `ink-prospector-vX.Y.Z`. Either way the workflow
publishes that section as the release notes (`python3 release_notes.py X.Y.Z` prints it) with a tar.gz of this folder.

## Unreleased

- Scans are now the same on every machine: the seed normal's sign (from `eigh`) depended on the numpy/LAPACK build,
  so on some seeds faces a and b swapped and the patch came out mirrored between machines. The sign is now pinned. Patches
  from older runs may have a and b the other way round on about half the seeds, and
  mirrored maps can shift text scores slightly.
- `letterscore.py INK.npy BACK.npy [VALID.npy]` names a missing or unreadable map, and maps of different sizes, instead
  of a numpy traceback; `--um` must be above 0 in both modes.
- `rank --tsv` / `--sheet` check their output path before scoring: a missing folder or a `--sheet` name that is not
  an image now stops at once, instead of after a whole run has been scored. `--letters` without `--tsv` is refused
  (it was ignored).
- `judge_whole.py`, `sheet_whole.py` and `textscore.py` run with missing or non-numeric arguments print their usage line
  instead of a traceback, and a count below 1 (`sheet_whole.py RUN -3 out.png`, which took all but the last 3) is
  refused.
- `stitch.py` and `build_viewer.py` run with too few arguments print their usage line instead of a traceback, and a
  mistyped option (`--topp`) is named instead of being read as a run folder. `stitch.py OUT` with no run no longer
  makes an empty OUT folder.
- `stitch.py` and `build_viewer.py` run directly name a flag whose value is missing or not a number (`--top: give 1
  number`, `--within: give 6 numbers (got 1 2)`) instead of a Python traceback, and the viewer's "no usable patches"
  is a normal exit message rather than a failed assert.
- A negative count is refused instead of quietly taking all patches but the last N: `rank -n`, `stitch --top`,
  `viewer --full`, `vc_export.py -n` and `--every` (which must be 1 or more) now stop with a one-line message before
  writing anything.
- `--jobs 0` means one process per CPU core on every command that takes `--jobs` (`rank`, `viewer`, `stitch`,
  `vc_export.py`, `letterscore.py --dirs`); a negative count stops the command. `letterscore.py` used to run a negative
  or zero count quietly in one process.
- `prospect.py rank --within Z0 Z1 Y0 Y1 X0 X1` ranks only the patches whose seed lies in a voxel box, so one spot of a
  whole-scroll run can be checked without the rest (`--tsv` and `--sheet` follow it).
- `build_viewer.py`, `stitch.py` and `vc_export.py` run directly name a mistyped run folder ("not a scan run") instead of a
  traceback or a bare "no usable patches"; the check is one shared `runs.check_runs` that `prospect.py` uses too.
- `textscore.py <run> <um>` reads through the same patch reader as `rank`, so it lists one-shard scans and score_tifxyz
  folders (it used to print nothing for them), skips cut-off rows and stops with an error on a mistyped folder.
- `prospect.py status` estimates the time left for each unfinished folder from its own pace so far ("about 6.0 h
  left at this folder's pace"). It counts a scan's seeds with the same `runs.lattice` that scan.py walks.
- Viewer: Up/Down arrow keys step through the patch list (the selected patch's maps follow). The live demo page is
  brought up to the current viewer and a test keeps the two identical.
- A scan killed while writing a scores.tsv row no longer loses that patch or glues the next row onto it: `scan.py`
  drops the cut-off row on resume and runs the patch again, and `rank`, `status`, `judge_whole.py` and the viewer skip it.
- build_viewer.py splits the thumbnail atlas into pages (atlas.jpg, atlas-1.jpg, ...) of 255 rows, so runs with more
  than about 1530 patches no longer fail to save past JPEG's 65500 px limit. Small runs still get one atlas.jpg.
- `stitch` finds candidate patch pairs with a KD-tree instead of testing every pair: 3,000 patches 8.6 s -> 22 ms for that step, identical sheets.
- `prospect.py --version` prints the release this copy is from (`+dev` when it has changes made after it).
- Release notes join wrapped changelog lines, and re-running the release workflow for a version refreshes its notes (its archive stays the tagged one).
- `viewer --within Z0 Z1 Y0 Y1 X0 X1` builds the page for one spot of a big run, as `rank --within` ranks it.
- `vc_export.py --within Z0 Z1 Y0 Y1 X0 X1` hands only one spot of a big run to VC3D, as `rank --within` ranks it.
- `stitch --within Z0 Z1 Y0 Y1 X0 X1` stitches only one spot of a big run (also on `stitch.py`).
- A `--within` box with a low edge not below its high edge (a swapped pair) is refused with a message instead of silently keeping no patches.
- `score_tifxyz.py` checks `--crop`, `--tile` and `--scroll` before making `--out`: a swapped or negative crop, a tile under 2 nodes, or an unknown scroll (now listing the known ones) stops with a message instead of a traceback or an empty run.
- An unknown `--scroll` (in `prospect.py` and `score_tifxyz.py`) suggests the closest known name, so `pherc0306b` or `PHerc306B` says "did you mean PHerc0306B?", and lists the scrolls in scrolls.json.
- `status` also estimates a shard set's time left: the fullest shard's missing patches at the set's mean pace, counting shards that never started.
- `rank --apart VOXELS` lists one patch per spot: a patch is skipped when a better one already listed has its seed closer than that.
- `vc_export.py --apart VOXELS` hands VC3D one hit per spot, applied before `-n` so the top N are N different places.
- `viewer --apart VOXELS` (and `build_viewer.py --apart`) shows one patch per spot, so a page of a whole-scroll run is not
  filled by the neighbouring tiles of its best spot.
- `--apart` of 0, below 0 or nan is refused with a message (rank, viewer, `vc_export.py`) instead of silently keeping every tile.
- `--min-area` drops slivers before their maps are read and scored, not after: same list, faster on big runs (800
  patches, 3 in 4 slivers, `--min-area 0.1`: 4.3 s to 1.2 s median of 3, cold score cache).
- `--within` likewise drops patches outside the box before their maps are read (rank, viewer, stitch, `vc_export.py`):
  same list, and a spot of a big run is scored alone (800 patches, box holding 80: 4.5 s to 0.5 s median of 3, cold cache).
- `rank --jobs N` scores a run read for the first time in N processes, with the same list (800 patches on 4 cores: 4.0 s to
  1.1 s median of 3); `runs.patches(..., jobs=N)` for scripts.
- `viewer --jobs N` and `vc_export.py --jobs N` score in N processes too, with the same page and hits; `--jobs 0` is refused
  before anything is written.
- `rank --tsv FILE --letters --jobs N` runs letterscore in N processes too, with the same table (400 patches on 4 cores:
  3.2 s to 0.85 s median of 3).
- `stitch --jobs N` scores in N processes too, with the same sheets; every command that reads a run now takes `--jobs`.

## 0.1.0 (2026-11-28)

First tagged release: everything from the November 2026 public release up to #65.

### Find ink without a mesh
- `prospect.py scan`: seeds a lattice in a box, grows a small mesh-free patch on each uncovered sheet, reads both
  faces with the ink reader and ranks patches by a text score. Resume-safe; `--shard i/n` splits a box between machines.
- `prospect.py rank`, `status`, `stitch`, `viewer`, `spread`: rank and browse runs, check shard progress, stitch top
  patches into sheets, build a static viewer, grow one hit outward.
- Whole-scroll and dense-box runners (`run_whole.sh`, `run_box.sh`) with `judge_whole.py` and `sheet_whole.py`.
- Local zarr input, and OME-Zarr / remote volumes through `LazyVol` with a disk cache and an optional memory cap
  (`--max-cache-gb`, #25).

### Score existing segments
- `score_tifxyz.py` scores tifxyz segments (#21), a whole sheet tile by tile (#23), with `--resume` (#27),
  `--shard` (#28), `--limit` chunks (#49), progress and time left (#48). Large grids are memory-mapped (#29); tiles
  with no CT under them are skipped (#42); a failing tile no longer ends the run (#34).

### Letter-likeness
- `letterscore.py` (#24): a letter-likeness score for ink maps, calibrated gates (#26), a halo term that rejects haze
  cut into letter-sized forms (#41), the pass rule a map failed (#44). `--dirs` batches skip broken folders (#46),
  tell apart folders with the same name (#53), expand parent folders (#54) and run in parallel with `--jobs` (#55).
- `rank --tsv --letters` adds the letterscore columns to the table (#47).

### Hand hits to Volume Cartographer
- `export_tifxyz.py` writes tifxyz that villa's reader loads (#16); `vc_export.py` and VC grow hand hits to VC3D (#20).
- Auto mode with VC grow and fibre snapping (#40, #43).

### App
- `prospect.py serve`: local server and web UI to run and browse scans (#36), with a letter-likeness column (#37),
  sheet stitching (#39) and a read-only demo on GitHub Pages (#38).

### Viewer and ranking
- Full-size ink maps of the best patches (#32), each tile's tifxyz window and a fixed known-text percent (#30),
  `rank --tsv` (#33), `--min-area` in rank, viewer and vc_export (#51, #52), `status` shows what each shard has left and counts rows of each status (#31, #50).

### Speed
- Text and letter scores are remembered per patch while its images are unchanged (#61, #62).
- `render_fast` samples only valid pixels of partly valid tiles: about 1.8x faster with identical output on a
  synthetic patch (#64).

### Robustness
- Bad `--shard`, `--box`, `--spacing` and `--limit` values, missing tifxyz files and folders that hold no scan stop
  with a message before anything is written (#56, #57, #58, #59, #60, #63).
- `judge_whole.py` and `sheet_whole.py` share one candidate rule and read one-shard runs (#65).
- Cut-off or broken cache chunks are fetched again instead of crashing (#35, #45).
- `seed_frame` ignores isolated specks (#22, thanks @Johnsmr429).
- Tests and CI on Ubuntu and macOS (#17).

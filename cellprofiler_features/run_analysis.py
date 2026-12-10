"""Run analysis_fixed.cppipe once per plate, over the images_<plate_id>
folders (now containing both raw images and illum .npy files from
run_illum.py), writing each plate's measurements into its own
measurements_<plate_id> folder, written straight into --existing_root
(default F:\\BamH1) alongside your original 12 plates -- matching the
existing convention that build_well_vectors.py expects
(F:\\BamH1\\measurements_<plate_id>\\bbbc021_*.csv) with no manual move
step needed afterward.

analysis_fixed.cppipe's ExportToSpreadsheet is configured to write into
a "measurements" subfolder of whatever -o you pass it, so for each plate
we pass -o <root>\\measurements_<plate_id>_tmp (a scratch folder under
--root), then move the files up out of the nested "measurements"
subfolder into --existing_root\\measurements_<plate_id> directly
(flattening), and remove the now-empty tmp folder.

Same cross-drive CellProfiler bug as run_illum.py applies: cwd is forced
to C:\\.

Plates are fully independent, so --jobs lets several CellProfiler.exe
instances run at once (one per plate) to use more of the machine's
cores instead of processing plates one at a time.

Run:  python run_analysis.py --jobs 4
"""
import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--root", default=r"D:\BamH1\remaining",
                help="folder containing images_<plate_id> subfolders")
p.add_argument("--existing_root", default=r"F:\BamH1",
                help="where final measurements_<plate_id> folders are written "
                     "(same place your original 12 plates live)")
p.add_argument("--pipeline", default=r"D:\BamH1\BamH1_workshop_cellimaging\analysis_fixed.cppipe")
p.add_argument("--cellprofiler", default=r"C:\Program Files\CellProfiler\CellProfiler.exe")
p.add_argument("--jobs", type=int, default=4,
                help="number of plates to process concurrently (each is its own "
                     "CellProfiler.exe process)")
args = p.parse_args()

ROOT = Path(args.root)
EXISTING_ROOT = Path(args.existing_root)
plate_dirs = sorted(ROOT.glob("images_*"))
if not plate_dirs:
    raise SystemExit(f"No images_* folders under {ROOT}")
print(f"Found {len(plate_dirs)} plate folder(s) to run analysis on, {args.jobs} at a time.")


def process_plate(d):
    plate_id = d.name.removeprefix("images_")
    final_dir = EXISTING_ROOT / f"measurements_{plate_id}"
    if final_dir.exists():
        return f"{plate_id}: already has {final_dir}, skipped."

    tmp_dir = ROOT / f"measurements_{plate_id}_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [args.cellprofiler, "-c", "-r", "-p", args.pipeline,
           "-i", str(d), "-o", str(tmp_dir)]
    result = subprocess.run(cmd, cwd="C:\\")
    if result.returncode != 0:
        raise RuntimeError(f"CellProfiler failed on {plate_id} (exit code {result.returncode})")

    nested = tmp_dir / "measurements"
    if not nested.exists():
        raise RuntimeError(f"Expected {nested} from ExportToSpreadsheet but it's missing.")

    final_dir.mkdir(parents=True, exist_ok=True)
    for f in nested.iterdir():
        shutil.move(str(f), str(final_dir / f.name))
    nested.rmdir()
    # move any remaining top-level output (e.g. Experiment.csv) up too
    for f in tmp_dir.iterdir():
        shutil.move(str(f), str(final_dir / f.name))
    tmp_dir.rmdir()
    return f"{plate_id}: done -> {final_dir}"


with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    futures = {pool.submit(process_plate, d): d for d in plate_dirs}
    for fut in as_completed(futures):
        d = futures[fut]
        try:
            print(fut.result())
        except Exception as e:
            print(f"{d.name}: FAILED - {e}")

print(f"\nDone. measurements_<plate_id> folders written under {EXISTING_ROOT}")

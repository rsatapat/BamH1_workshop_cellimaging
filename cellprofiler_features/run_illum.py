"""Run illum_fixed.cppipe once per plate, over the images_<plate_id>
folders that filtered_download.py created under --root.

Each plate's illumination-correction .npy files are saved into that same
images_<plate_id> folder (alongside the raw images), matching how
analysis_fixed.cppipe expects to find them.

Known Windows CellProfiler bug: CellProfiler.exe crashes on startup
(os.path.relpath ValueError) if the process's current working directory
is on a different drive than CellProfiler.exe itself (C:\\Program Files\\
CellProfiler). We work around this by setting cwd="C:\\" for the
subprocess -- the -i/-o paths themselves can still point anywhere.

Run:  python run_illum.py
"""
import argparse
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--root", default=r"D:\BamH1\remaining",
                help="folder containing images_<plate_id> subfolders")
p.add_argument("--pipeline", default=r"D:\BamH1\BamH1_workshop_cellimaging\illum_fixed.cppipe")
p.add_argument("--cellprofiler", default=r"C:\Program Files\CellProfiler\CellProfiler.exe")
args = p.parse_args()

ROOT = Path(args.root)
plate_dirs = sorted(ROOT.glob("images_*"))
if not plate_dirs:
    raise SystemExit(f"No images_* folders under {ROOT}")
print(f"Found {len(plate_dirs)} plate folder(s) to run illum on.")

for d in plate_dirs:
    print(f"\n=== {d.name} ===")
    cmd = [args.cellprofiler, "-c", "-r", "-p", args.pipeline,
           "-i", str(d), "-o", str(d)]
    result = subprocess.run(cmd, cwd="C:\\")
    if result.returncode != 0:
        raise SystemExit(f"CellProfiler failed on {d.name} (exit code {result.returncode})")

print(f"\nDone. Illumination .npy files written into each images_<plate_id> folder.")

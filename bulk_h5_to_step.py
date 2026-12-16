#!/opt/conda/envs/rl_render/bin/python
"""
Bulk DeepCAD H5 → STEP converter.

For each H5 file in --h5_dir, re-uses the already-generated rapidcadpy Python
scripts in --py_dir (produced by deepcadh5_to_rapidcadpy_to_step.py), patches
the import line to use OpenCascadeOcpApp, appends an app.to_step() call, and
executes the patched script in a subprocess.

Subfolder structure is mirrored from the H5 directory into --out_dir.

Prerequisites
-------------
- rapidcadpy at ~/rapidcadpy  (or set RAPIDCADPY_PATH)
- /opt/conda/envs/rl_render python with OCP + trimesh

Usage
-----
    /opt/conda/envs/rl_render/bin/python bulk_h5_to_step.py \\
        --h5_dir  /mnt/data/deepcad_h5 \\
        --py_dir  /mnt/data/rapidcadpy \\
        --out_dir /mnt/data/deepcad_step \\
        [--workers 4] \\
        [--timeout 60]
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PYTHON = "/opt/conda/envs/rl_render/bin/python"
RAPIDCADPY_PATH = os.environ.get("RAPIDCADPY_PATH", str(Path.home() / "rapidcadpy"))

# Header substitution: replace InventorApp import with OCC backend
_INVENTOR_IMPORT = "from rapidcadpy import InventorApp"
_OCC_IMPORT = "from rapidcadpy.integrations.ocp.app import OpenCascadeOcpApp as InventorApp"


def _patch_script(py_text: str, step_out: str) -> str:
    """Return a patched version of the generated rapidcadpy script that:
    - Swaps InventorApp for OpenCascadeOcpApp
    - Appends an app.to_step() call
    """
    patched = py_text.replace(_INVENTOR_IMPORT, _OCC_IMPORT, 1)
    patched += f"\napp.to_step({step_out!r})\n"
    return patched


# ---------------------------------------------------------------------------
# Worker — must be at module level for multiprocessing pickling
# ---------------------------------------------------------------------------
def _worker(args):
    """
    Process one H5 file: patch its corresponding .py script and execute it.

    args tuple: (py_path, step_out, timeout, rel_path)
    """
    py_path, step_out, timeout, rel_path = args
    result = {
        "rel_path": rel_path,
        "success": False,
        "error": None,
        "step_file": step_out,
        "duration_s": 0.0,
    }

    if not py_path.exists():
        result["error"] = f"py script not found: {py_path}"
        return result

    py_text = py_path.read_text()
    patched = _patch_script(py_text, step_out)

    env = os.environ.copy()
    env["PYTHONPATH"] = RAPIDCADPY_PATH + os.pathsep + env.get("PYTHONPATH", "")

    t0 = time.time()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, prefix="h5step_"
    ) as tmp:
        tmp.write(patched)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [PYTHON, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        result["duration_s"] = time.time() - t0

        if proc.returncode != 0:
            result["error"] = proc.stderr.strip()[-500:]  # keep tail of stderr
        elif not Path(step_out).exists():
            result["error"] = "script ran but STEP file was not created"
        else:
            result["success"] = True
    except subprocess.TimeoutExpired:
        result["error"] = f"timeout after {timeout}s"
        result["duration_s"] = timeout
    except Exception as exc:
        result["error"] = str(exc)
        result["duration_s"] = time.time() - t0
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Bulk-convert DeepCAD H5 files to STEP via rapidcadpy + OpenCascadeOcpApp."
    )
    parser.add_argument("--h5_dir", type=Path, required=True,
                        help="Root directory of DeepCAD H5 files")
    parser.add_argument("--py_dir", type=Path, required=True,
                        help="Root directory of pre-generated rapidcadpy .py scripts")
    parser.add_argument("--out_dir", type=Path, required=True,
                        help="Root output directory for STEP files (subfolder structure mirrored)")
    parser.add_argument("--workers", type=int,
                        default=max(1, min(os.cpu_count() or 1, 8)),
                        help="Parallel worker processes (default: min(cpu_count, 8))")
    parser.add_argument("--timeout", type=int, default=60,
                        help="Per-file subprocess timeout in seconds (default: 60)")
    parser.add_argument("--summary_csv", type=Path, default=None,
                        help="Path for summary CSV (default: out_dir/h5_summary.csv)")
    args = parser.parse_args()

    for d in (args.h5_dir, args.py_dir):
        if not d.exists():
            print(f"Error: directory not found: {d}", file=sys.stderr)
            sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Discover H5 files
    # ------------------------------------------------------------------
    h5_files = sorted(args.h5_dir.rglob("*.h5"))
    if not h5_files:
        print(f"No .h5 files found under {args.h5_dir}")
        sys.exit(0)

    print(f"Found {len(h5_files):,} H5 files under {args.h5_dir}")

    # ------------------------------------------------------------------
    # Build task list
    # ------------------------------------------------------------------
    tasks = []
    skipped = 0
    missing_py = 0

    for h5_path in h5_files:
        rel = h5_path.relative_to(args.h5_dir)           # e.g. 0000/00000007.h5
        stem = h5_path.stem                               # e.g. 00000007

        out_subdir = args.out_dir / rel.parent            # e.g. out_dir/0000
        step_out = str(out_subdir / f"{stem}.step")

        if Path(step_out).exists():
            skipped += 1
            continue

        # Find the corresponding .py script
        py_path = args.py_dir / rel.parent / f"{stem}.py"
        if not py_path.exists():
            missing_py += 1
            continue

        out_subdir.mkdir(parents=True, exist_ok=True)
        tasks.append((py_path, step_out, args.timeout, str(rel)))

    if skipped:
        print(f"Skipping {skipped:,} already-converted files, {len(tasks):,} remaining.")
    if missing_py:
        print(f"Warning: {missing_py:,} H5 files have no corresponding .py script — "
              f"run deepcadh5_to_rapidcadpy_to_step.py first.")

    if not tasks:
        print("Nothing to do.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Process with worker pool
    # ------------------------------------------------------------------
    results = []
    successful = 0
    failed = 0
    total = len(tasks)
    width = len(str(total))

    print(f"Processing {total:,} files with {args.workers} worker(s)…\n")

    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, task): task for task in tasks}
            done = 0
            for future in as_completed(futures):
                done += 1
                result = future.result()
                results.append(result)

                rel_path = result["rel_path"]
                dur = result["duration_s"]
                if result["success"]:
                    successful += 1
                    print(f"[{done:{width}}/{total}] ✓ {rel_path}  ({dur:.1f}s)")
                else:
                    failed += 1
                    err = (result["error"] or "")[:120]
                    print(f"[{done:{width}}/{total}] ✗ {rel_path}  — {err}")

    except KeyboardInterrupt:
        print("\nInterrupted. Writing partial summary…")

    # ------------------------------------------------------------------
    # Write summary CSV
    # ------------------------------------------------------------------
    csv_path = args.summary_csv or (args.out_dir / "h5_summary.csv")
    fieldnames = ["rel_path", "success", "duration_s", "step_file", "error"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(results, key=lambda x: x.get("rel_path", "")):
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Done:  {successful:,} succeeded  |  {failed:,} failed  |  {skipped:,} already existed (skipped)")
    if missing_py:
        print(f"       {missing_py:,} H5 files had no .py counterpart (run h5→py step first)")
    print(f"STEP → {args.out_dir}")
    print(f"CSV  → {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

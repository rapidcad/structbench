#!/opt/conda/envs/rl_render/bin/python
"""
Bulk STEP → FEA load-case JSON converter.

Recursively scans --step_dir, mirrors the subfolder structure under --out_dir,
and calls the heuristic logic from structdata.py for each STEP file.

Usage:
    /opt/conda/envs/rl_render/bin/python bulk_convert.py \
        --step_dir /mnt/data/deepcad_step \
        --out_dir  /mnt/data/eepcad_fea \
        [--workers 4] \
        [--resume] \
        [--force_newtons 1000] \
        [--face_tol 0.05] \
        [--box_pad 0.1] \
        [--prefer_opposing 0.85] \
        [--summary_csv results.csv]
"""

import argparse
import csv
import os
import sys
import types
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Stub missing optional modules so structdata.py can be imported cleanly.
#
# Problem 1: structdata.py top-level `from load_case_parser import parse_load_case`
#   → stub with a module whose parse_load_case raises (caught by try/except in
#     process_step_file, so visualization is simply skipped).
#
# Problem 2: structdata.py bottom section does
#   `from deepcad_to_loadcase import process_step_file, ...`
#   which would overwrite the real definitions with MagicMocks.
#   Solution: stub deepcad_to_loadcase with a module whose __getattr__ looks up
#   names in the partially-initialised structdata module (which is already in
#   sys.modules at that point), so the "overwrite" just assigns the real
#   function back to itself.
# ---------------------------------------------------------------------------

# Stub 1 – load_case_parser
if "load_case_parser" not in sys.modules:
    _lcp = types.ModuleType("load_case_parser")
    def _parse_load_case_stub(*a, **kw):
        raise RuntimeError("load_case_parser not available – visualization skipped")
    _lcp.parse_load_case = _parse_load_case_stub
    sys.modules["load_case_parser"] = _lcp

# Stub 2 – deepcad_to_loadcase: re-export whatever is already in structdata
if "deepcad_to_loadcase" not in sys.modules:
    class _StructdataReExport(types.ModuleType):
        """
        Stub for deepcad_to_loadcase that mirrors attributes from the
        in-progress structdata import.  When Python executes
            from deepcad_to_loadcase import process_step_file
        it calls __getattr__("process_step_file"), which returns the real
        function already defined in structdata's namespace — preventing the
        accidental overwrite that a MagicMock stub would cause.
        """
        def __getattr__(self, name: str):
            sd = sys.modules.get("structdata")
            if sd is not None:
                return sd.__dict__.get(name)  # None is fine for unused names
            return None

    sys.modules["deepcad_to_loadcase"] = _StructdataReExport("deepcad_to_loadcase")

sys.path.insert(0, str(Path(__file__).parent))
from structdata import process_step_file  # noqa: E402


# ---------------------------------------------------------------------------
# Worker — must be module-level for multiprocessing pickling.
# On Linux the default start method is `fork`, so forked workers inherit the
# parent's sys.modules (with the real process_step_file already set up).
# ---------------------------------------------------------------------------
def _worker(args):
    step_path, out_dir, force_newtons, face_tol, box_pad, prefer_opposing, rel_path = args
    result = process_step_file(
        step_path, out_dir, force_newtons, face_tol, box_pad, prefer_opposing
    )
    result["rel_path"] = rel_path
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Bulk-convert STEP files to FEA load-case JSONs, preserving subfolder structure."
    )
    parser.add_argument("--step_dir", type=Path, required=True,
                        help="Root directory containing STEP files (searched recursively)")
    parser.add_argument("--out_dir", type=Path, required=True,
                        help="Root output directory (subfolder structure mirrored from step_dir)")
    parser.add_argument("--workers", type=int,
                        default=max(1, min(os.cpu_count() or 1, 8)),
                        help="Parallel worker processes (default: min(cpu_count, 8))")
    parser.add_argument("--resume", action="store_true",
                        help="Skip STEP files whose output JSON already exists")
    parser.add_argument("--force_newtons", type=float, default=1000.0)
    parser.add_argument("--face_tol", type=float, default=0.05,
                        help="Face thickness tolerance as fraction of part size (default 0.05)")
    parser.add_argument("--box_pad", type=float, default=0.1,
                        help="Selector box padding as fraction of part size (default 0.1)")
    parser.add_argument("--prefer_opposing", type=float, default=0.85,
                        help="Opposing-face selection threshold (default 0.85)")
    parser.add_argument("--summary_csv", type=Path, default=None,
                        help="Path for summary CSV (default: out_dir/summary.csv)")
    args = parser.parse_args()

    if not args.step_dir.exists():
        print(f"Error: step_dir not found: {args.step_dir}", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Discover STEP files
    # ------------------------------------------------------------------
    step_files: list[Path] = []
    for pattern in ("*.step", "*.stp", "*.STEP", "*.STP"):
        step_files.extend(args.step_dir.rglob(pattern))
    step_files = sorted(set(step_files))

    if not step_files:
        print("Warning: no STEP files found under", args.step_dir, file=sys.stderr)
        sys.exit(0)

    print(f"Found {len(step_files):,} STEP files under {args.step_dir}")

    # ------------------------------------------------------------------
    # Build task list, preserving subfolder structure
    # ------------------------------------------------------------------
    tasks = []
    skipped = 0
    for step_path in step_files:
        rel = step_path.relative_to(args.step_dir)   # e.g. 0000/00003007.step
        out_subdir = args.out_dir / rel.parent        # e.g. eepcad_fea/0000/
        out_json = out_subdir / f"{step_path.stem}.json"

        if args.resume and out_json.exists():
            skipped += 1
            continue

        out_subdir.mkdir(parents=True, exist_ok=True)
        tasks.append((
            step_path,
            out_subdir,
            args.force_newtons,
            args.face_tol,
            args.box_pad,
            args.prefer_opposing,
            str(rel),
        ))

    if skipped:
        print(f"Resuming: skipping {skipped:,} already-converted files, "
              f"{len(tasks):,} remaining.")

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
                if result["success"]:
                    successful += 1
                    num_c = result.get("num_constraints", 1)
                    num_l = result.get("num_loads", 1)
                    num_cyl = result.get("num_cylinders", 0)
                    cyl_info = (
                        f", {num_cyl}×cyl={result.get('cylinder_radii', '')}mm"
                        if num_cyl > 0 else ""
                    )
                    print(
                        f"[{done:{width}}/{total}] ✓ {rel_path} "
                        f"({num_c}×C {num_l}×L dir={result['load_direction']}{cyl_info})"
                    )
                else:
                    failed += 1
                    print(
                        f"[{done:{width}}/{total}] ✗ {rel_path} — {result['error']}"
                    )

    except KeyboardInterrupt:
        print("\nInterrupted by user. Writing partial summary…")

    # ------------------------------------------------------------------
    # Write summary CSV
    # ------------------------------------------------------------------
    csv_path = args.summary_csv or (args.out_dir / "summary.csv")
    fieldnames = [
        "rel_path", "step_file", "success",
        "num_constraints", "num_loads", "num_cylinders",
        "constraint_area", "load_area", "cylinder_radii",
        "load_direction", "constraint_volume", "load_volume",
        "json_file", "error", "viz_error",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(results, key=lambda x: x.get("rel_path", "")):
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Done:  {successful:,} succeeded  |  {failed:,} failed  |  {skipped:,} skipped")
    print(f"JSON → {args.out_dir}")
    print(f"CSV  → {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Merge per-task training data directories into master CSVs.

For each task, the number of valid rows is determined by the output files
(mechanical_energies, thermal_dissipation, region_to_material,
region_to_material_thermal). Input files (orientations, centroids, edges,
metadata) are truncated to that count to handle tasks that crashed mid-run
(inputs written but solver never finished).

Usage:
    python3 merge_training_data.py training_data/
    python3 merge_training_data.py training_data/ --dry-run
"""

import argparse
import csv
import re
import sys
from pathlib import Path


FIXED_WIDTH_WITH_HEADER = ["physical_inputs.csv", "realization_metadata.csv"]
VARIABLE_WIDTH_NO_HEADER = [
    "grain_orientations.csv",
    "grain_centroids.csv",
    "edges.csv",
    "mechanical_energies.csv",
    "thermal_dissipation.csv",
    "region_to_material.csv",
    "region_to_material_thermal.csv",
    "interface_dissipation.csv",
]

OUTPUT_FILES = ["mechanical_energies.csv", "thermal_dissipation.csv", "region_to_material.csv", "region_to_material_thermal.csv", "interface_dissipation.csv"]


def count_lines(path):
    if not path.exists():
        return 0
    with open(path, "r") as f:
        return sum(1 for line in f if line.strip())


def count_csv_rows(path):
    if not path.exists():
        return 0
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        rows = 0
        for i, _ in enumerate(reader):
            if i == 0:
                continue  # skip header
            rows += 1
    return rows


def task_valid_rows(task_dir):
    """Return the number of valid rows based on output files."""
    counts = [count_lines(task_dir / f) for f in OUTPUT_FILES]
    counts = [c for c in counts if c > 0]
    if not counts:
        return 0
    return min(counts)


def find_task_dirs(parent):
    task_dirs = []
    for d in parent.iterdir():
        if d.is_dir() and re.match(r"^task_\d+$", d.name):
            num = int(d.name.split("_")[1])
            task_dirs.append((num, d))
    task_dirs.sort(key=lambda x: x[0])
    return [d for _, d in task_dirs]


def merge_fixed_width(parent, task_dirs, filename, row_limits, dry_run=False):
    out_path = parent / filename
    rows_written = 0

    with open(out_path, "w", newline="") as out_f:
        writer = csv.writer(out_f)
        header_written = False

        for task_dir, limit in zip(task_dirs, row_limits):
            src = task_dir / filename
            if not src.exists():
                continue

            with open(src, "r", newline="") as in_f:
                reader = csv.reader(in_f)
                data_rows = 0
                for i, row in enumerate(reader):
                    if i == 0 and not header_written:
                        writer.writerow(row)
                        header_written = True
                    elif i == 0 and header_written:
                        continue
                    else:
                        if data_rows >= limit:
                            break
                        if not dry_run:
                            writer.writerow(row)
                        rows_written += 1
                        data_rows += 1

    return rows_written


def merge_variable_width(parent, task_dirs, filename, row_limits, dry_run=False):
    out_path = parent / filename
    rows_written = 0

    with open(out_path, "w") as out_f:
        for task_dir, limit in zip(task_dirs, row_limits):
            src = task_dir / filename
            if not src.exists():
                continue

            count = 0
            with open(src, "r") as in_f:
                for line in in_f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if count >= limit:
                        break
                    if not dry_run:
                        out_f.write(stripped + "\n")
                    rows_written += 1
                    count += 1

    return rows_written


def main():
    parser = argparse.ArgumentParser(
        description="Merge per-task training data into master CSVs"
    )
    parser.add_argument(
        "training_dir",
        help="Parent training data directory containing task_* subdirectories",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be merged without writing files",
    )
    args = parser.parse_args()

    parent = Path(args.training_dir).resolve()
    if not parent.is_dir():
        print(f"Error: {parent} is not a directory")
        return 1

    task_dirs = find_task_dirs(parent)
    if not task_dirs:
        print(f"Error: no task_* subdirectories found in {parent}")
        return 1

    print(f"Found {len(task_dirs)} task directories")

    row_limits = []
    total_valid = 0
    total_dropped = 0
    for d in task_dirs:
        valid = task_valid_rows(d)
        input_rows = count_lines(d / "grain_orientations.csv")
        dropped = max(0, input_rows - valid)
        total_dropped += dropped
        row_limits.append(valid)
        total_valid += valid

    print(f"Valid rows (from outputs): {total_valid}")
    if total_dropped > 0:
        print(f"Dropped orphaned input rows: {total_dropped}")
        for d, v, t in [(d, task_valid_rows(d), count_lines(d / "grain_orientations.csv")) for d in task_dirs]:
            if t > v:
                print(f"  {d.name}: {t - v} orphaned rows ({v} valid, {t} input)")

    print(f"\nMerging into {parent}/")

    total_rows = 0

    print("\nFixed-width files (with header):")
    for filename in FIXED_WIDTH_WITH_HEADER:
        n = merge_fixed_width(parent, task_dirs, filename, row_limits, args.dry_run)
        print(f"  {filename}: {n} data rows")
        total_rows += n

    print("\nVariable-width files (no header):")
    for filename in VARIABLE_WIDTH_NO_HEADER:
        n = merge_variable_width(parent, task_dirs, filename, row_limits, args.dry_run)
        print(f"  {filename}: {n} data rows")
        total_rows += n

    print(f"\nTotal: {total_rows} rows across all files")
    if args.dry_run:
        print("(dry run — no files written)")

    return 0


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

FIELDS = [
    "gm_id",
    "record_id",
    "rotation_deg",
    "pgv_cm_s",
    "pipe_id",
    "status_name",
    "last_time_s",
    "processing_time_s",
    "stop_reason",
    "stop_pipe_type",
    "stop_strain",
]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize pipeline result JSON files into CSV, JSONL, or JSON."
    )
    parser.add_argument("result_dir", help="Directory containing result JSON files, e.g. out/strain_01.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output file. Defaults to <result_dir>_summary.<format> in the result directory parent.",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "jsonl", "json"),
        default="csv",
        help="Output format. Default: csv.",
    )
    parser.add_argument(
        "--ground-motion-dir",
        default=str(ROOT / "data" / "ground_motions_strain"),
        help="Fallback directory for ground-motion metadata JSON files. Default: data/ground_motions_strain.",
    )
    parser.add_argument("--limit", type=int, help="Only summarize the first N result files.")
    parser.add_argument("--no-progress", action="store_true", help="Disable the progress bar.")
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _metadata_path(result: dict[str, Any], gm_id: str, ground_motion_dir: Path) -> Path | None:
    metadata_file = (
        result.get("inputs", {})
        .get("ground_motion", {})
        .get("metadata_file")
    )
    if metadata_file:
        path = Path(metadata_file)
        if path.exists():
            return path

    fallback = ground_motion_dir / f"{gm_id}.json"
    if fallback.exists():
        return fallback
    return None


def _pgv_cm_s(result: dict[str, Any], gm_id: str, ground_motion_dir: Path) -> float | None:
    path = _metadata_path(result, gm_id, ground_motion_dir)
    if path is None:
        return None
    metadata = _read_json(path)
    return metadata.get("pgv_cm_s")


def _row_from_result(path: Path, ground_motion_dir: Path) -> dict[str, Any]:
    result = _read_json(path)
    ground_motion = result.get("inputs", {}).get("ground_motion", {})
    pipeline = result.get("inputs", {}).get("pipeline", {})
    status = result.get("status", {})
    stop = result.get("results", {}).get("stop") or {}

    gm_id = ground_motion.get("id")
    if not gm_id:
        gm_id = path.name.split("__", 1)[0]

    return {
        "gm_id": gm_id,
        "record_id": ground_motion.get("record_id"),
        "rotation_deg": ground_motion.get("rotation_deg"),
        "pgv_cm_s": _pgv_cm_s(result, gm_id, ground_motion_dir),
        "pipe_id": pipeline.get("id"),
        "status_name": status.get("name"),
        "last_time_s": status.get("last_time_s"),
        "processing_time_s": status.get("processing_time_s"),
        "stop_reason": stop.get("reason"),
        "stop_pipe_type": stop.get("pipe_type"),
        "stop_strain": stop.get("strain"),
    }


def _default_output_path(result_dir: Path, fmt: str) -> Path:
    return result_dir.parent / f"{result_dir.name}_summary.{fmt}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


def main() -> int:
    args = _build_parser().parse_args()
    result_dir = Path(args.result_dir).expanduser().resolve()
    ground_motion_dir = Path(args.ground_motion_dir).expanduser().resolve()

    if not result_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    output = Path(args.output).expanduser().resolve() if args.output else _default_output_path(result_dir, args.format)
    result_files = sorted(result_dir.glob("*.json"))
    if args.limit is not None:
        result_files = result_files[: args.limit]

    iterator = result_files
    if tqdm is not None and not args.no_progress:
        iterator = tqdm(result_files, desc="Summarizing", unit="file")

    rows = [_row_from_result(path, ground_motion_dir) for path in iterator]

    output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "csv":
        _write_csv(output, rows)
    elif args.format == "jsonl":
        _write_jsonl(output, rows)
    else:
        _write_json(output, rows)

    print(f"Wrote {len(rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)

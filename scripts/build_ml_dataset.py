#!/usr/bin/env python3
"""Build the versioned dataset for the seismic pipe-damage ML surrogate.

The source FEM repository remains authoritative.  This script reads its generated
ground-motion and pipe metadata plus the FEM summary CSV files, then writes a
fully documented Parquet dataset.  It represents every non-simulated
motion--pipe pair as inferred no damage, while retaining both strict and
conservative policies for FEM numerical failures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm


SOURCE_NAMES = [
    "inferred_no_damage",
    "fem_no_damage",
    "fem_damage",
    "fem_failed",
]
SOURCE_INFERRED, SOURCE_FEM_NO_DAMAGE, SOURCE_FEM_DAMAGE, SOURCE_FEM_FAILED = range(4)


@dataclass(frozen=True)
class Motion:
    gm_key: int
    gm_id: str
    record_id: str
    event_id: str
    rotation_deg: float
    pga_gal: float
    pgv_cm_s: float
    pgd_cm: float
    avs30_mps: float
    si_cm_s: float
    was_simulated: bool


@dataclass(frozen=True)
class Pipe:
    pipe_key: int
    pipe_id: str
    ss_rate: float
    pe_rate: float
    ot_rate: float


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-motion-dir", type=Path, default=root / "data" / "ground_motions")
    parser.add_argument("--pipe-dir", type=Path, default=root / "data" / "pipelines_1000")
    parser.add_argument(
        "--record-si-csv",
        type=Path,
        default=root / "data" / "ground_motions_strain_00_unique_record_ids.csv",
        help="Record-level spectral-intensity table with record_id and si_cm_s columns.",
    )
    parser.add_argument("--fem-summary-dir", type=Path, default=root / "out")
    parser.add_argument("--output-dir", type=Path, default=root / "out" / "ml_dataset_v1")
    parser.add_argument(
        "--record-component",
        help="Keep only records whose final underscore-delimited component matches this value (for example, '00').",
    )
    parser.add_argument(
        "--strict-only",
        action="store_true",
        help="Exclude FEM dt_min failures so every retained FEM pair has a non-null damage_strict label.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic event splits.")
    parser.add_argument(
        "--rows-per-shard",
        type=int,
        default=1_000_000,
        help="Approximate maximum number of full-pair training rows per Parquet shard.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        print("\nDATASET VALIDATION ERROR", file=sys.stderr)
        print(pformat({"error": message}, sort_dicts=False), file=sys.stderr)
        raise ValueError(message)


def source_dictionary() -> pa.Array:
    return pa.array(SOURCE_NAMES, type=pa.string())


def source_array(codes: np.ndarray) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(pa.array(codes, type=pa.int8()), source_dictionary())


def nullable_bool(values: np.ndarray) -> pa.Array:
    """Convert 0/1/-1 values to Boolean, where -1 represents null."""
    return pa.array(values.astype(np.bool_), mask=values < 0, type=pa.bool_())


def csv_data_row_count(paths: Iterable[Path]) -> int:
    """Count CSV data rows for deterministic progress bars."""
    total = 0
    for path in paths:
        with path.open() as handle:
            total += max(0, sum(1 for _ in handle) - 1)
    return total


def load_simulated_gm_ids(summary_paths: Iterable[Path]) -> set[str]:
    simulated: set[str] = set()
    paths = list(summary_paths)
    total_rows = csv_data_row_count(paths)
    for path in tqdm(paths, desc="Indexing FEM motions", unit="file"):
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames is not None and "gm_id" in reader.fieldnames, f"Missing gm_id in {path}")
            for row in reader:
                gm_id = (row.get("gm_id") or "").strip()
                require(gm_id, f"Empty gm_id in {path}")
                simulated.add(gm_id)
    tqdm.write(f"Indexed {len(simulated):,} simulated motion instances from {total_rows:,} FEM rows.")
    return simulated


def load_record_si(path: Path) -> dict[str, float]:
    require(path.is_file(), f"SI table does not exist: {path}")
    values: dict[str, float] = {}
    blank_record_ids: list[str] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"record_id", "si_cm_s"}
        require(reader.fieldnames is not None and required <= set(reader.fieldnames), f"Invalid SI table schema: {path}")
        for row in reader:
            record_id = (row.get("record_id") or "").strip()
            raw_si = (row.get("si_cm_s") or "").strip()
            require(record_id, f"Empty record_id in SI table: {path}")
            require(record_id not in values, f"Duplicate record_id {record_id!r} in SI table: {path}")
            if not raw_si:
                blank_record_ids.append(record_id)
                continue
            si_cm_s = float(raw_si)
            require(math.isfinite(si_cm_s) and si_cm_s >= 0.0, f"Invalid si_cm_s for {record_id} in SI table: {path}")
            values[record_id] = si_cm_s
    if blank_record_ids:
        message = "SI values are required, but one or more si_cm_s cells are blank."
        print("\nDATASET VALIDATION ERROR", file=sys.stderr)
        print(
            pformat(
                {
                    "error": message,
                    "si_table": str(path),
                    "blank_si_count": len(blank_record_ids),
                    "sample_blank_record_ids": blank_record_ids[:20],
                },
                sort_dicts=False,
            ),
            file=sys.stderr,
        )
        raise ValueError(message)
    require(values, f"SI table is empty: {path}")
    return values


def validate_si_completeness(motions: list[Motion], record_si: dict[str, float]) -> None:
    catalogue_record_ids = {motion.record_id for motion in motions}
    table_record_ids = set(record_si)
    missing_from_table = sorted(catalogue_record_ids - table_record_ids)
    extra_table_records = sorted(table_record_ids - catalogue_record_ids)
    if missing_from_table or extra_table_records:
        message = "SI table record IDs do not exactly match the ground-motion catalogue."
        print("\nDATASET VALIDATION ERROR", file=sys.stderr)
        print(
            pformat(
                {
                    "error": message,
                    "si_completeness": {
            "catalogue_base_records": len(catalogue_record_ids),
            "records_missing_from_si_table": len(missing_from_table),
            "extra_records_in_si_table": len(extra_table_records),
            "sample_missing_from_table": missing_from_table[:10],
            "sample_extra_table_records": extra_table_records[:10],
                    },
                },
                sort_dicts=False,
            ),
            file=sys.stderr,
        )
        raise ValueError(message)


def load_motions(
    gm_dir: Path, simulated_ids: set[str], record_si: dict[str, float], record_component: str | None
) -> tuple[list[Motion], dict[str, int]]:
    paths = sorted(path for path in gm_dir.glob("*.json") if path.name != "catalog.json")
    require(paths, f"No ground-motion JSON files found in {gm_dir}")
    raw: list[dict[str, Any]] = []
    required = ("gm_id", "record_id", "event_id", "rotation_deg", "pga_gal", "pgv_cm_s", "pgd_cm", "avs30_mps")
    for path in tqdm(paths, desc="Loading motion metadata", unit="motion"):
        with path.open() as handle:
            item = json.load(handle)
        missing = [name for name in required if item.get(name) is None]
        require(not missing, f"Missing {missing} in {path}")
        raw.append(item)

    raw.sort(key=lambda item: str(item["gm_id"]))
    gm_ids = [str(item["gm_id"]) for item in raw]
    require(len(gm_ids) == len(set(gm_ids)), "Duplicate gm_id values in ground-motion metadata.")
    unknown_simulated = simulated_ids - set(gm_ids)
    require(not unknown_simulated, f"FEM summaries reference unknown gm_id values: {sorted(unknown_simulated)[:5]}")
    if record_component is not None:
        record_component = record_component.strip()
        require(record_component, "--record-component must not be blank")
        raw = [item for item in raw if str(item["record_id"]).rsplit("_", 1)[-1] == record_component]
        require(raw, f"No ground-motion records end with component {record_component!r}")

    motions: list[Motion] = []
    for index, item in enumerate(raw):
        record_id = str(item["record_id"])
        require(record_id in record_si, f"Missing required si_cm_s for record_id {record_id!r}")
        motions.append(
            Motion(
                gm_key=index,
                gm_id=str(item["gm_id"]),
                record_id=record_id,
                event_id=str(item["event_id"]),
                rotation_deg=float(item["rotation_deg"]),
                pga_gal=float(item["pga_gal"]),
                pgv_cm_s=float(item["pgv_cm_s"]),
                pgd_cm=float(item["pgd_cm"]),
                avs30_mps=float(item["avs30_mps"]),
                si_cm_s=record_si[record_id],
                was_simulated=str(item["gm_id"]) in simulated_ids,
            )
        )
    return motions, {motion.gm_id: motion.gm_key for motion in motions}


def load_pipes(pipe_dir: Path) -> tuple[list[Pipe], dict[str, int]]:
    paths = sorted(pipe_dir.glob("pipe_*.json"))
    require(paths, f"No pipe JSON files found in {pipe_dir}")
    raw: list[dict[str, Any]] = []
    for path in tqdm(paths, desc="Loading pipe metadata", unit="pipe"):
        with path.open() as handle:
            item = json.load(handle)
        rates = item.get("realized_material_rates") or {}
        required = ("pipe_id",)
        missing = [name for name in required if item.get(name) is None]
        require(not missing, f"Missing {missing} in {path}")
        for rate_name in ("SS_rate", "PE_rate", "OT_rate"):
            require(rates.get(rate_name) is not None, f"Missing realized_material_rates.{rate_name} in {path}")
        item["_rates"] = rates
        raw.append(item)

    raw.sort(key=lambda item: str(item["pipe_id"]))
    pipe_ids = [str(item["pipe_id"]) for item in raw]
    require(len(pipe_ids) == len(set(pipe_ids)), "Duplicate pipe_id values in pipe metadata.")
    pipes: list[Pipe] = []
    for index, item in enumerate(raw):
        rates = item["_rates"]
        ss_rate = float(rates["SS_rate"])
        pe_rate = float(rates["PE_rate"])
        ot_rate = float(rates["OT_rate"])
        require(all(0.0 <= rate <= 1.0 for rate in (ss_rate, pe_rate, ot_rate)), f"Invalid rates for {item['pipe_id']}")
        require(math.isclose(ss_rate + pe_rate + ot_rate, 1.0, abs_tol=1e-8), f"Rates do not sum to one for {item['pipe_id']}")
        pipes.append(Pipe(index, str(item["pipe_id"]), ss_rate, pe_rate, ot_rate))
    return pipes, {pipe.pipe_id: pipe.pipe_key for pipe in pipes}


def write_dimensions(output_dir: Path, motions: list[Motion], pipes: list[Pipe]) -> None:
    motion_table = pa.table(
        {
            "gm_key": pa.array([motion.gm_key for motion in motions], type=pa.uint32()),
            "gm_id": pa.array([motion.gm_id for motion in motions], type=pa.string()),
            "record_id": pa.array([motion.record_id for motion in motions], type=pa.string()),
            "event_id": pa.array([motion.event_id for motion in motions], type=pa.string()),
            "rotation_deg": pa.array([motion.rotation_deg for motion in motions], type=pa.float32()),
            "pga_gal": pa.array([motion.pga_gal for motion in motions], type=pa.float32()),
            "pgv_cm_s": pa.array([motion.pgv_cm_s for motion in motions], type=pa.float32()),
            "pgd_cm": pa.array([motion.pgd_cm for motion in motions], type=pa.float32()),
            "avs30_m_s": pa.array([motion.avs30_mps for motion in motions], type=pa.float32()),
            "si_cm_s": pa.array([motion.si_cm_s for motion in motions], type=pa.float32()),
            "was_simulated": pa.array([motion.was_simulated for motion in motions], type=pa.bool_()),
        }
    )
    pq.write_table(motion_table, output_dir / "motions.parquet", compression="zstd", use_dictionary=True)

    pipe_table = pa.table(
        {
            "pipe_key": pa.array([pipe.pipe_key for pipe in pipes], type=pa.uint16()),
            "pipe_id": pa.array([pipe.pipe_id for pipe in pipes], type=pa.string()),
            "ss_rate": pa.array([pipe.ss_rate for pipe in pipes], type=pa.float32()),
            "pe_rate": pa.array([pipe.pe_rate for pipe in pipes], type=pa.float32()),
            "ot_rate": pa.array([pipe.ot_rate for pipe in pipes], type=pa.float32()),
        }
    )
    pq.write_table(pipe_table, output_dir / "pipes.parquet", compression="zstd", use_dictionary=True)


def classify_fem_row(row: dict[str, str], source_path: Path) -> tuple[int, int, int]:
    status = (row.get("status_name") or "").strip()
    reason = (row.get("stop_reason") or "").strip()
    if status == "stopped" and reason == "strain_limit":
        return 1, 1, SOURCE_FEM_DAMAGE
    if status == "completed":
        return 0, 0, SOURCE_FEM_NO_DAMAGE
    if status == "failed" and reason == "dt_min":
        return -1, 1, SOURCE_FEM_FAILED
    raise ValueError(f"Unexpected FEM status in {source_path}: status={status!r}, stop_reason={reason!r}")


def write_fem_outcomes(
    summary_paths: list[Path],
    output_dir: Path,
    gm_keys: dict[str, int],
    pipe_keys: dict[str, int],
    strict_only: bool,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], Counter[str]]:
    """Write actual FEM outcomes and return compact labels indexed by gm and pipe key."""
    schema = pa.schema(
        [
            ("gm_key", pa.uint32()),
            ("pipe_key", pa.uint16()),
            ("status_name", pa.string()),
            ("stop_reason", pa.string()),
            ("damage_strict", pa.bool_()),
            ("damage_conservative", pa.bool_()),
            ("label_source", pa.dictionary(pa.int8(), pa.string())),
        ]
    )
    writer = pq.ParquetWriter(output_dir / "fem_outcomes.parquet", schema, compression="zstd", use_dictionary=True)
    fem_by_gm: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    counters: Counter[str] = Counter()
    buffered: dict[str, list[Any]] = defaultdict(list)

    def flush() -> None:
        if not buffered["gm_key"]:
            return
        strict = np.asarray(buffered["damage_strict"], dtype=np.int8)
        conservative = np.asarray(buffered["damage_conservative"], dtype=np.int8)
        source_codes = np.asarray(buffered["source_code"], dtype=np.int8)
        table = pa.Table.from_arrays(
            [
                pa.array(buffered["gm_key"], type=pa.uint32()),
                pa.array(buffered["pipe_key"], type=pa.uint16()),
                pa.array(buffered["status_name"], type=pa.string()),
                pa.array(buffered["stop_reason"], type=pa.string()),
                nullable_bool(strict),
                pa.array(conservative.astype(np.bool_), type=pa.bool_()),
                source_array(source_codes),
            ],
            schema=schema,
        )
        writer.write_table(table)
        buffered.clear()

    total_rows = csv_data_row_count(summary_paths)
    try:
        with tqdm(total=total_rows, desc="Writing FEM outcomes", unit="row") as progress:
            for path in summary_paths:
                with path.open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    required = {"gm_id", "pipe_id", "status_name", "stop_reason"}
                    require(reader.fieldnames is not None and required <= set(reader.fieldnames), f"Invalid summary schema: {path}")
                    for row in reader:
                        gm_id = (row.get("gm_id") or "").strip()
                        pipe_id = (row.get("pipe_id") or "").strip()
                        if gm_id not in gm_keys:
                            progress.update(1)
                            continue
                        require(pipe_id in pipe_keys, f"Unknown pipe_id {pipe_id!r} in {path}")
                        gm_key = gm_keys[gm_id]
                        pipe_key = pipe_keys[pipe_id]
                        strict, conservative, source_code = classify_fem_row(row, path)
                        if gm_key not in fem_by_gm:
                            fem_by_gm[gm_key] = (
                                np.full(len(pipe_keys), -2, dtype=np.int8),
                                np.full(len(pipe_keys), -2, dtype=np.int8),
                                np.full(len(pipe_keys), -2, dtype=np.int8),
                            )
                        strict_values, conservative_values, source_values = fem_by_gm[gm_key]
                        require(strict_values[pipe_key] == -2, f"Duplicate FEM pair: ({gm_id}, {pipe_id})")
                        strict_values[pipe_key] = strict
                        conservative_values[pipe_key] = conservative
                        source_values[pipe_key] = source_code

                        if strict_only and strict < 0:
                            progress.update(1)
                            continue

                        buffered["gm_key"].append(gm_key)
                        buffered["pipe_key"].append(pipe_key)
                        buffered["status_name"].append((row.get("status_name") or "").strip())
                        buffered["stop_reason"].append((row.get("stop_reason") or "").strip() or None)
                        buffered["damage_strict"].append(strict)
                        buffered["damage_conservative"].append(conservative)
                        buffered["source_code"].append(source_code)
                        counters[SOURCE_NAMES[source_code]] += 1
                        progress.update(1)
                        if len(buffered["gm_key"]) >= 250_000:
                            flush()
            flush()
    finally:
        writer.close()

    for gm_key, (strict_values, conservative_values, source_values) in fem_by_gm.items():
        missing = np.count_nonzero(strict_values == -2)
        require(missing == 0, f"Simulated gm_key {gm_key} is missing {missing} pipe outcomes.")
        require(np.all(conservative_values >= 0), f"Missing conservative labels for gm_key {gm_key}")
        require(np.all(source_values >= 0), f"Missing label sources for gm_key {gm_key}")
    return fem_by_gm, counters


def make_motion_splits(motions: list[Motion], seed: int) -> dict[int, str]:
    require(len(motions) >= 10, "At least ten motion instances are required for train/validation/test splits.")
    shuffled = [motion.gm_key for motion in motions]
    random.Random(seed).shuffle(shuffled)
    n_motions = len(shuffled)
    n_test = max(1, round(n_motions * 0.10))
    n_validation = max(1, round(n_motions * 0.10))
    test_keys = set(shuffled[:n_test])
    validation_keys = set(shuffled[n_test : n_test + n_validation])
    return {
        gm_key: "test" if gm_key in test_keys else "validation" if gm_key in validation_keys else "train"
        for gm_key in shuffled
    }


def write_splits(output_dir: Path, motions: list[Motion], motion_splits: dict[int, str]) -> Counter[str]:
    split_values = [motion_splits[motion.gm_key] for motion in motions]
    table = pa.table(
        {
            "gm_key": pa.array([motion.gm_key for motion in motions], type=pa.uint32()),
            "gm_id": pa.array([motion.gm_id for motion in motions], type=pa.string()),
            "record_id": pa.array([motion.record_id for motion in motions], type=pa.string()),
            "event_id": pa.array([motion.event_id for motion in motions], type=pa.string()),
            "split": pa.array(split_values, type=pa.string()),
        }
    )
    pq.write_table(table, output_dir / "motion_splits.parquet", compression="zstd", use_dictionary=True)
    return Counter(split_values)


class SplitShardWriter:
    def __init__(self, split_dir: Path, schema: pa.Schema, rows_per_shard: int):
        self.split_dir = split_dir
        self.schema = schema
        self.rows_per_shard = rows_per_shard
        self.writer: pq.ParquetWriter | None = None
        self.rows_in_shard = 0
        self.shard_index = 0
        self.total_rows = 0

    def _open(self) -> None:
        self.split_dir.mkdir(parents=True, exist_ok=True)
        path = self.split_dir / f"part-{self.shard_index:05d}.parquet"
        self.writer = pq.ParquetWriter(path, self.schema, compression="zstd", use_dictionary=True)
        self.rows_in_shard = 0
        self.shard_index += 1

    def write(self, table: pa.Table) -> None:
        if self.writer is None:
            self._open()
        if self.rows_in_shard and self.rows_in_shard + table.num_rows > self.rows_per_shard:
            self.writer.close()
            self._open()
        require(self.writer is not None, "Shard writer did not open.")
        self.writer.write_table(table)
        self.rows_in_shard += table.num_rows
        self.total_rows += table.num_rows

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def training_schema() -> pa.Schema:
    return pa.schema(
        [
            ("gm_key", pa.uint32()),
            ("pipe_key", pa.uint16()),
            ("pga_gal", pa.float32()),
            ("pgv_cm_s", pa.float32()),
            ("pgd_cm", pa.float32()),
            ("avs30_m_s", pa.float32()),
            ("si_cm_s", pa.float32()),
            ("rotation_deg", pa.float32()),
            ("ss_rate", pa.float32()),
            ("pe_rate", pa.float32()),
            ("ot_rate", pa.float32()),
            ("damage_strict", pa.bool_()),
            ("damage_conservative", pa.bool_()),
            ("label_source", pa.dictionary(pa.int8(), pa.string())),
        ]
    )


def build_training_table(
    selected_motions: list[Motion],
    pipes: list[Pipe],
    fem_by_gm: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    schema: pa.Schema,
    strict_only: bool,
) -> pa.Table:
    n_pipes = len(pipes)
    pipe_keys = np.asarray([pipe.pipe_key for pipe in pipes], dtype=np.uint16)
    ss_rates = np.asarray([pipe.ss_rate for pipe in pipes], dtype=np.float32)
    pe_rates = np.asarray([pipe.pe_rate for pipe in pipes], dtype=np.float32)
    ot_rates = np.asarray([pipe.ot_rate for pipe in pipes], dtype=np.float32)
    inferred_strict = np.zeros(n_pipes, dtype=np.int8)
    inferred_conservative = np.zeros(n_pipes, dtype=np.int8)
    inferred_sources = np.full(n_pipes, SOURCE_INFERRED, dtype=np.int8)

    gm_keys: list[np.ndarray] = []
    pga: list[np.ndarray] = []
    pgv: list[np.ndarray] = []
    pgd: list[np.ndarray] = []
    avs30: list[np.ndarray] = []
    si: list[np.ndarray] = []
    rotation: list[np.ndarray] = []
    strict: list[np.ndarray] = []
    conservative: list[np.ndarray] = []
    sources: list[np.ndarray] = []
    for motion in selected_motions:
        gm_keys.append(np.full(n_pipes, motion.gm_key, dtype=np.uint32))
        pga.append(np.full(n_pipes, motion.pga_gal, dtype=np.float32))
        pgv.append(np.full(n_pipes, motion.pgv_cm_s, dtype=np.float32))
        pgd.append(np.full(n_pipes, motion.pgd_cm, dtype=np.float32))
        avs30.append(np.full(n_pipes, motion.avs30_mps, dtype=np.float32))
        si.append(np.full(n_pipes, motion.si_cm_s, dtype=np.float32))
        rotation.append(np.full(n_pipes, motion.rotation_deg, dtype=np.float32))
        labels = fem_by_gm.get(motion.gm_key)
        if labels is None:
            strict.append(inferred_strict)
            conservative.append(inferred_conservative)
            sources.append(inferred_sources)
        else:
            strict.append(labels[0])
            conservative.append(labels[1])
            sources.append(labels[2])

    strict_values = np.concatenate(strict)
    conservative_values = np.concatenate(conservative)
    source_codes = np.concatenate(sources)
    repetitions = len(selected_motions)
    row_mask = strict_values >= 0 if strict_only else np.ones(strict_values.size, dtype=bool)
    return pa.Table.from_arrays(
        [
            pa.array(np.concatenate(gm_keys)[row_mask], type=pa.uint32()),
            pa.array(np.tile(pipe_keys, repetitions)[row_mask], type=pa.uint16()),
            pa.array(np.concatenate(pga)[row_mask], type=pa.float32()),
            pa.array(np.concatenate(pgv)[row_mask], type=pa.float32()),
            pa.array(np.concatenate(pgd)[row_mask], type=pa.float32()),
            pa.array(np.concatenate(avs30)[row_mask], type=pa.float32()),
            pa.array(np.concatenate(si)[row_mask], type=pa.float32()),
            pa.array(np.concatenate(rotation)[row_mask], type=pa.float32()),
            pa.array(np.tile(ss_rates, repetitions)[row_mask], type=pa.float32()),
            pa.array(np.tile(pe_rates, repetitions)[row_mask], type=pa.float32()),
            pa.array(np.tile(ot_rates, repetitions)[row_mask], type=pa.float32()),
            nullable_bool(strict_values[row_mask]),
            pa.array(conservative_values[row_mask].astype(np.bool_), type=pa.bool_()),
            source_array(source_codes[row_mask]),
        ],
        schema=schema,
    )


def write_training_shards(
    output_dir: Path,
    motions: list[Motion],
    pipes: list[Pipe],
    fem_by_gm: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    motion_splits: dict[int, str],
    rows_per_shard: int,
    strict_only: bool,
) -> tuple[Counter[str], Counter[str], int]:
    require(rows_per_shard >= len(pipes), "rows-per-shard must be at least the number of pipes.")
    schema = training_schema()
    shard_writers = {
        split: SplitShardWriter(output_dir / "training_shards" / f"split={split}", schema, rows_per_shard)
        for split in ("train", "validation", "test")
    }
    motions_per_batch = max(1, min(500, rows_per_shard // len(pipes)))
    buffers: dict[str, list[Motion]] = {split: [] for split in shard_writers}
    source_counts: Counter[str] = Counter()

    with tqdm(total=len(motions) * len(pipes), desc="Writing training pairs", unit="pair") as progress:
        def flush(split: str) -> None:
            selected = buffers[split]
            if not selected:
                return
            table = build_training_table(selected, pipes, fem_by_gm, schema, strict_only)
            shard_writers[split].write(table)
            progress.update(table.num_rows)
            code_counts = np.asarray(table.column("label_source").combine_chunks().indices.to_numpy(), dtype=np.int8)
            for code, count in Counter(code_counts.tolist()).items():
                source_counts[SOURCE_NAMES[code]] += count
            buffers[split] = []

        try:
            for motion in motions:
                split = motion_splits[motion.gm_key]
                buffers[split].append(motion)
                if len(buffers[split]) >= motions_per_batch:
                    flush(split)
            for split in buffers:
                flush(split)
        finally:
            for writer in shard_writers.values():
                writer.close()
    rows_by_split = Counter({split: writer.total_rows for split, writer in shard_writers.items()})
    return rows_by_split, source_counts, motions_per_batch


def write_metadata_files(
    output_dir: Path,
    source_paths: list[Path],
    summary: dict[str, Any],
    record_component: str | None,
    strict_only: bool,
) -> None:
    feature_schema = {
        "identifiers_not_model_inputs": ["gm_key", "pipe_key", "gm_id", "pipe_id", "record_id", "event_id"],
        "base_model_features": [
            "pga_gal",
            "pgv_cm_s",
            "pgd_cm",
            "avs30_m_s",
            "ss_rate",
            "pe_rate",
            "ot_rate",
        ],
        "additional_motion_features": ["si_cm_s", "rotation_deg"],
        "si_cm_s_note": "SI is record-level and independent of rotation. A numeric SI value is required for every record.",
        "numeric_storage_type": "float32",
    }
    label_policy = {
        "primary_training_label": "damage_strict",
        "damage_strict": {
            "fem_stopped_strain_limit": 1,
            "fem_completed": 0,
            "fem_failed_dt_min": "excluded" if strict_only else None,
            "non_simulated_motion_pipe_pair": 0,
        },
        "damage_conservative": {
            "fem_stopped_strain_limit": 1,
            "fem_completed": 0,
            "fem_failed_dt_min": 1,
            "non_simulated_motion_pipe_pair": 0,
        },
        "source_codes": {str(index): name for index, name in enumerate(SOURCE_NAMES)},
    }
    component_note = (
        f"Only ground-motion records whose final record-id component is `{record_component}` are included.\n\n"
        if record_component is not None
        else ""
    )
    strict_note = (
        "FEM `dt_min` failures are excluded, so every retained FEM pair has a non-null `damage_strict` label.\n"
        if strict_only
        else "FEM `dt_min` failures remain null in `damage_strict` and are positive in `damage_conservative`.\n"
    )
    dataset_readme = f"""# {output_dir.name}

This dataset is derived from the seismic-pipe FEM repository. Non-simulated
motions are assigned inferred no-damage labels under the documented engineering
assumption that they cannot damage any pipe. {strict_note}

{component_note}`damage_strict` is the primary training label.

`si_cm_s` is joined by `record_id` and therefore repeated for every rotation of
the same base record. A numeric SI value is required for every catalogue record.

Use `motion_splits.parquet` for train/validation/test membership. Motion
instances are randomly assigned independently, using the recorded split seed.
`training_shards/` holds the ML-ready pair table.
"""
    (output_dir / "README.md").write_text(dataset_readme)
    (output_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2, sort_keys=True) + "\n")
    (output_dir / "label_policy.json").write_text(json.dumps(label_policy, indent=2, sort_keys=True) + "\n")
    manifest = {
        "dataset_name": output_dir.name,
        "format": "Parquet with Zstandard compression",
        "source_fem_summaries": [str(path) for path in source_paths],
        **summary,
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def parquet_rows(paths: Iterable[Path]) -> int:
    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


def validate_output(
    output_dir: Path,
    motions: list[Motion],
    pipes: list[Pipe],
    fem_by_gm: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fem_counts: Counter[str],
    rows_by_split: Counter[str],
    source_counts: Counter[str],
    motion_splits: dict[int, str],
    strict_only: bool,
) -> dict[str, Any]:
    require(pq.ParquetFile(output_dir / "motions.parquet").metadata.num_rows == len(motions), "motions row-count validation failed")
    require(pq.ParquetFile(output_dir / "pipes.parquet").metadata.num_rows == len(pipes), "pipes row-count validation failed")
    fem_rows = pq.ParquetFile(output_dir / "fem_outcomes.parquet").metadata.num_rows
    require(fem_rows == sum(fem_counts.values()), "FEM outcome row-count validation failed")
    expected_full_rows = len(motions) * len(pipes)
    fem_failed_rows = int(sum(np.count_nonzero(labels[0] < 0) for labels in fem_by_gm.values()))
    expected_training_rows = expected_full_rows - fem_failed_rows if strict_only else expected_full_rows
    require(sum(rows_by_split.values()) == expected_training_rows, "Training shard row-count validation failed")
    expected_inferred = (len(motions) - sum(1 for motion in motions if motion.was_simulated)) * len(pipes)
    require(source_counts["inferred_no_damage"] == expected_inferred, "Inferred-zero count validation failed")
    for source_name in ("fem_no_damage", "fem_damage"):
        require(source_counts[source_name] == fem_counts[source_name], f"Training source count mismatch for {source_name}")
    if strict_only:
        require(source_counts["fem_failed"] == 0, "Strict-only dataset contains FEM failure rows")
    else:
        require(source_counts["fem_failed"] == fem_counts["fem_failed"], "Training source count mismatch for fem_failed")
    require(len(motion_splits) == len(motions), "Motion split mapping is incomplete")
    require(len(set(motion_splits.values())) == 3, "One or more data splits are empty")
    require(all(split in {"train", "validation", "test"} for split in motion_splits.values()), "Invalid split value")

    shard_paths = sorted((output_dir / "training_shards").glob("split=*/*.parquet"))
    require(parquet_rows(shard_paths) == expected_training_rows, "Parquet shard metadata count validation failed")
    return {
        "validation": "passed",
        "expected_full_pair_rows": expected_full_rows,
        "excluded_fem_error_rows": fem_failed_rows if strict_only else 0,
        "actual_training_shard_rows": sum(rows_by_split.values()),
        "strict_trainable_rows": expected_full_rows - fem_failed_rows,
        "strict_damage_rows": fem_counts["fem_damage"],
        "conservative_damage_rows": fem_counts["fem_damage"] + fem_counts["fem_failed"],
        "inferred_no_damage_rows": expected_inferred,
    }


def main() -> None:
    args = parse_args()
    require(args.rows_per_shard > 0, "rows-per-shard must be positive")
    summary_paths = sorted(args.fem_summary_dir.glob("strain_*_summary.csv"))
    require(summary_paths, f"No FEM summaries matching strain_*_summary.csv in {args.fem_summary_dir}")
    simulated_ids = load_simulated_gm_ids(summary_paths)
    record_si = load_record_si(args.record_si_csv)
    motions, gm_keys = load_motions(args.ground_motion_dir, simulated_ids, record_si, args.record_component)
    selected_record_ids = {motion.record_id for motion in motions}
    record_si = {record_id: value for record_id, value in record_si.items() if record_id in selected_record_ids}
    pipes, pipe_keys = load_pipes(args.pipe_dir)
    validate_si_completeness(motions, record_si)

    output_dir = args.output_dir
    if output_dir.exists():
        require(args.overwrite, f"Output directory already exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    write_dimensions(output_dir, motions, pipes)
    fem_by_gm, fem_counts = write_fem_outcomes(summary_paths, output_dir, gm_keys, pipe_keys, args.strict_only)
    require(sum(1 for motion in motions if motion.was_simulated) == len(fem_by_gm), "Simulated motion/FEM outcome mismatch")
    motion_splits = make_motion_splits(motions, args.seed)
    motions_by_split = write_splits(output_dir, motions, motion_splits)
    rows_by_split, source_counts, motions_per_batch = write_training_shards(
        output_dir, motions, pipes, fem_by_gm, motion_splits, args.rows_per_shard, args.strict_only
    )
    validation = validate_output(
        output_dir, motions, pipes, fem_by_gm, fem_counts, rows_by_split, source_counts, motion_splits, args.strict_only
    )
    summary = {
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split_seed": args.seed,
        "ground_motion_instances": len(motions),
        "base_records": len({motion.record_id for motion in motions}),
        "record_si_csv": str(args.record_si_csv),
        "record_si_values": len(record_si),
        "record_component_filter": args.record_component,
        "strict_only": args.strict_only,
        "events": len({motion.event_id for motion in motions}),
        "split_unit": "ground_motion_instance",
        "simulated_motion_instances": len(fem_by_gm),
        "pipe_configurations": len(pipes),
        "fem_outcome_rows": sum(fem_counts.values()),
        "fem_label_counts": dict(sorted(fem_counts.items())),
        "motion_instances_by_split": dict(sorted(motions_by_split.items())),
        "training_rows_by_split": dict(sorted(rows_by_split.items())),
        "training_label_source_counts": dict(sorted(source_counts.items())),
        "motions_per_training_write_batch": motions_per_batch,
        **validation,
    }
    write_metadata_files(output_dir, summary_paths, summary, args.record_component, args.strict_only)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

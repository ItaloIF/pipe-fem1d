from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.pipelines import PipelineGenerationSpec, generate_pipeline_catalog


def _load_material_distributions(path: Path) -> dict[str, dict[str, list[float]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    bins = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    ss_probs = [float(row["Tohoku_SS_perc"]) / 100.0 for row in rows]
    pe_probs = [float(row["Tohoku_PE_perc"]) / 100.0 for row in rows]
    ot_probs = [1.0 - (ss + pe) for ss, pe in zip(ss_probs, pe_probs)]

    return {
        "SS": {"bins": bins, "probs": ss_probs},
        "PE": {"bins": bins, "probs": pe_probs},
        "OT": {"bins": bins, "probs": ot_probs},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate random pipeline configurations and metadata files.")
    parser.add_argument("--material-rates", help="CSV file with Tohoku_SS_perc and Tohoku_PE_perc columns.")
    parser.add_argument("--output-dir", required=True, help="Directory where pipeline JSON files will be written.")
    parser.add_argument("--count", type=int, default=10, help="Number of pipeline configurations to generate.")
    parser.add_argument("--segments", type=int, default=90, help="Number of pipeline segments per configuration.")
    parser.add_argument("--diameter", default="50", help="Pipeline diameter catalog key.")
    parser.add_argument("--seed", type=int, help="Optional random seed for reproducible generation.")
    parser.add_argument("--dataset-prefix", default="pipe", help="Prefix for generated pipeline identifiers.")
    parser.add_argument("--element-length", type=float, default=5.5, help="Element length in meters.")
    parser.add_argument("--joint-length", type=float, default=0.09, help="Joint length in meters.")
    parser.add_argument("--full-ss", action="store_true", help="Generate pipelines with all segments forced to SS.")
    args = parser.parse_args()

    if not args.full_ss and not args.material_rates:
        parser.error("--material-rates is required unless --full-ss is used.")

    material_dists = None
    if args.material_rates:
        material_dists = _load_material_distributions(Path(args.material_rates))

    entries = generate_pipeline_catalog(
        PipelineGenerationSpec(
            count=args.count,
            n_segments=args.segments,
            diameter_name=args.diameter,
            material_dists=material_dists,
            output_dir=Path(args.output_dir),
            seed=args.seed,
            dataset_prefix=args.dataset_prefix,
            element_length_m=args.element_length,
            joint_length_m=args.joint_length,
            full_ss=args.full_ss,
        )
    )
    print(f"Generated {len(entries)} pipeline configurations in {args.output_dir}")


if __name__ == "__main__":
    main()

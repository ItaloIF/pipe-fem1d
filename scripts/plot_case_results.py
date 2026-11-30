from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot max strain for a completed case.")
    parser.add_argument("case_id", help="Case/model identifier.")
    parser.add_argument("--output", help="Optional output image path.")
    parser.add_argument("--title", help="Optional figure title.")
    args = parser.parse_args()

    from source.line_models import load_data_line_1D
    from source.line_plot import plot_max_strain

    model = load_data_line_1D(args.case_id, ["pipes_coor", "ground_coor", "pipes_stressStrain_02"])
    plot_max_strain(model, out_file=args.output, titlex=args.title)


if __name__ == "__main__":
    main()

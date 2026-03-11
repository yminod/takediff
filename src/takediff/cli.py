from __future__ import annotations

import argparse
import json
from pathlib import Path

from takediff.config import AnalysisConfig, AnalysisInputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="takediff")
    parser.add_argument("old_file", type=Path)
    parser.add_argument("new_file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--same-threshold", type=float, default=0.18)
    parser.add_argument("--changed-threshold", type=float, default=0.32)
    parser.add_argument("--min-segment-duration-sec", type=float, default=0.5)
    parser.add_argument("--decision-hop-sec", type=float, default=0.5)
    parser.add_argument("--decision-window-sec", type=float, default=1.0)
    parser.add_argument("--smoothing-sec", type=float, default=1.5)
    parser.add_argument("--evaluate-sample", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    from takediff.pipeline import run_analysis

    parser = build_parser()
    args = parser.parse_args(argv)
    config = AnalysisConfig(
        same_threshold=args.same_threshold,
        changed_threshold=args.changed_threshold,
        min_segment_duration_sec=args.min_segment_duration_sec,
        decision_hop_sec=args.decision_hop_sec,
        decision_window_sec=args.decision_window_sec,
        smoothing_sec=args.smoothing_sec,
    )
    result = run_analysis(
        AnalysisInputs(
            old_file=args.old_file,
            new_file=args.new_file,
            out_dir=args.out,
            evaluate_sample=args.evaluate_sample,
        ),
        config,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0

"""Command-line interface: `python -m retail_causal_ml_lab.cli eval|summary`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import LabConfig
from .data import PanelConfig, generate_panel, summarize
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retail-causal-ml-lab")
    sub = parser.add_subparsers(dest="command", required=True)
    p_eval = sub.add_parser("eval", help="run the full labeled evaluation")
    p_eval.add_argument("--config", help="path to a JSON config file")
    p_eval.add_argument("--out", help="also write the JSON report to this path")
    sub.add_parser("summary", help="print the synthetic panel summary only")
    args = parser.parse_args(argv)

    if args.command == "summary":
        rows = generate_panel(PanelConfig())
        print(json.dumps({"data_label": "SYNTHETIC", **summarize(rows)}, indent=2))
        return 0
    cfg = LabConfig.from_json(args.config) if args.config else LabConfig()
    report = run_pipeline(cfg)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

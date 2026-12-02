"""Compute synthetic Filter validation from the paper YAML specification."""

import argparse
from pathlib import Path
from .filter_config import cases, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("export", "all", "f1", "f2", "f3", "f4"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        items = [c for c in cases(cfg) if args.stage in ("export", "all", c["stage"])]
        print(f"{args.stage}: {len(items)} cases under {cfg.root}")
        return
    if args.stage == "export":
        from .filter_io import export_inputs

        export_inputs(cfg, args.workers, args.overwrite)
    else:
        from .filter_score import run_scores

        run_scores(cfg, args.stage, args.workers, args.overwrite)


if __name__ == "__main__":
    main()

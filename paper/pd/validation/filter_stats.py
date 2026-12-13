"""Compute synthetic Filter validation using the paper protocol."""

import argparse
from pathlib import Path
from .filter_config import DEFAULT_ROOT, cases, filter_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fieldtrip-root", type=Path)
    parser.add_argument("--cleanline-root", type=Path)
    parser.add_argument("--removepli-root", type=Path)
    parser.add_argument(
        "--stage", choices=("export", "all", "f1", "f2", "f3", "f4"), default="all"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    cfg = filter_config(args.output_root)
    if args.dry_run:
        items = [c for c in cases(cfg) if args.stage in ("export", "all", c["stage"])]
        print(f"{args.stage}: {len(items)} cases under {cfg.root}")
        return
    if args.stage == "export":
        from .filter_io import export_inputs

        if not (args.fieldtrip_root and args.cleanline_root and args.removepli_root):
            parser.error(
                "Export requires --fieldtrip-root, --cleanline-root and --removepli-root."
            )
        export_inputs(
            cfg,
            fieldtrip_root=args.fieldtrip_root,
            cleanline_root=args.cleanline_root,
            removepli_root=args.removepli_root,
            workers=args.workers,
            overwrite=args.overwrite,
        )
    else:
        from .filter_score import run_scores

        run_scores(cfg, args.stage, args.workers, args.overwrite)


if __name__ == "__main__":
    main()

"""Command line for the experiments (phase 2).

  python src/run.py encode --encoder bioclinicalmodernbert --variant both
  python src/run.py stage --encoder bioclinicalmodernbert --variant both [--drop]   # RAM copy for training
  python src/run.py train --exp crossattn [--folds 0,1] [--seed 1] [--force]
  python src/run.py train --group classic      # classic, tabular_dl, text, fusion, late, all
  python src/run.py report
  python src/run.py evaluate                   # calibration, operating points, decision curves, subgroups
  python src/run.py analyze [--what shap,attention,subgroups]
"""

from __future__ import annotations

import argparse
import sys
import time


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_encode(args) -> int:
    from stroke_exp.config import ENCODERS
    from stroke_exp.data import load_cohort
    from stroke_exp.textenc import encode_cohort, store_dir

    enc = ENCODERS[args.encoder]
    for name in args.cohorts.split(","):
        cohort = load_cohort(name)
        encode_cohort(cohort.df, cohort.ids, enc, args.variant, store_dir(enc.key, args.variant, name),
                      device=args.device, tokens_per_batch=args.tokens_per_batch, log=log)
    return 0


def cmd_stage(args) -> int:
    from stroke_exp.textenc import stage_store, store_dir, unstage_store

    for name in args.cohorts.split(","):
        path = store_dir(args.encoder, args.variant, name)
        (unstage_store if args.drop else stage_store)(path, log=log)
    return 0


def cmd_train(args) -> int:
    from stroke_exp.runner import EXPERIMENTS, GROUPS, run_experiment

    names = args.exp.split(",") if args.exp else []
    for g in (args.group.split(",") if args.group else []):
        names += GROUPS[g]
    if not names:
        raise SystemExit("give --exp or --group")
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    for n in names:
        if n not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment {n}; known: {', '.join(EXPERIMENTS)}")
    for n in names:
        run_experiment(n, folds=folds, device=args.device, force=args.force, log=log, seed=args.seed)
    return 0


def cmd_report(args) -> int:
    from stroke_exp.report import write_report

    write_report(log=log)
    return 0


def cmd_evaluate(args) -> int:
    from stroke_exp.evaluation import run_clinical

    run_clinical(n_boot=args.n_boot, log=log)
    return 0


def cmd_analyze(args) -> int:
    from stroke_exp import analysis

    for what in args.what.split(","):
        getattr(analysis, f"run_{what}")(device=args.device, log=log)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--encoder", required=True)
    e.add_argument("--variant", default="both")
    e.add_argument("--cohorts", default="mimic_stroke,eicu_stroke")
    e.add_argument("--device", default="cuda")
    e.add_argument("--tokens-per-batch", type=int, default=24_000)
    t = sub.add_parser("train")
    t.add_argument("--exp", default="")
    t.add_argument("--group", default="")
    t.add_argument("--folds", default="")
    t.add_argument("--device", default="cuda")
    t.add_argument("--force", action="store_true")
    t.add_argument("--seed", type=int, default=0, help="0 = the original run; s > 0 = repeat with another seed")
    sg = sub.add_parser("stage", help="copy a text store to RAM (or --drop the copy)")
    sg.add_argument("--encoder", required=True)
    sg.add_argument("--variant", default="both")
    sg.add_argument("--cohorts", default="mimic_stroke,eicu_stroke")
    sg.add_argument("--drop", action="store_true")
    sub.add_parser("report")
    ev = sub.add_parser("evaluate", help="E4/E8 from saved predictions (CPU)")
    ev.add_argument("--n-boot", type=int, default=500)
    a = sub.add_parser("analyze")
    a.add_argument("--what", default="subgroups,shap,attention")
    a.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    return {"encode": cmd_encode, "stage": cmd_stage, "train": cmd_train, "report": cmd_report,
            "evaluate": cmd_evaluate, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

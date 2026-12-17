"""Command line for the experiments (phase 2).

  python src/run.py encode --encoder bioclinicalmodernbert --variant both
  python src/run.py stage --encoder bioclinicalmodernbert --variant both [--drop]   # RAM copy for training
  python src/run.py train --exp crossattn [--folds 0,1] [--seed 1] [--force] [--setting S24]
  python src/run.py train --group classic      # classic, tabular_dl, text, fusion, late, all
  python src/run.py report
  python src/run.py evaluate                   # calibration, operating points, decision curves, subgroups
  python src/run.py report --setting S24       # any command with --setting: R (default), S6, S12, S24
  python src/run.py horizons                   # the strict settings side by side (after their reports)
  python src/run.py train --exp mmtrans --split temporal [--setting S24]   # E7 temporal split
  python src/run.py report --split temporal [--setting S24]
  python src/run.py temporal                   # cross-validation and temporal split side by side
  python src/run.py eicu --exp catboost,mmtrans [--seed 1]   # eICU from saved checkpoints (E6)
  python src/run.py analyze [--what shap,attention,subgroups]
  python src/run.py explain [--what modality,tabular,text,cases]   # step 7: E10-E13 (specs/03)
  python src/run.py supplement [--what predictors,flow,sets,sites,hyper]   # supplement material (specs/03), CPU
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
        run_experiment(n, folds=folds, device=args.device, force=args.force, log=log, seed=args.seed,
                       setting=args.setting, split=args.split)
    return 0


def cmd_eicu(args) -> int:
    from stroke_exp.runner import add_eicu

    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    for n in args.exp.split(","):
        add_eicu(n, folds=folds, device=args.device, seed=args.seed, log=log, force=args.force)
    return 0


def _main_method_of_r() -> str | None:
    """The main method chosen on validation in setting R; the strict settings compare against it."""
    import json

    from stroke_exp.config import results_dir_for

    path = results_dir_for("R") / "tables" / "summary.json"
    return json.loads(path.read_text())["selection"]["main_method"] if path.exists() else None


def cmd_report(args) -> int:
    from stroke_exp.config import results_dir_for
    from stroke_exp.report import write_report

    if args.setting == "R" and args.split == "cv":
        write_report(log=log)
    else:
        write_report(results_dir_for(args.setting, args.split), log=log, with_cohort=False, setting=args.setting,
                     main_method=_main_method_of_r(), split=args.split)
    return 0


def cmd_temporal(args) -> int:
    from stroke_exp.report import write_temporal

    write_temporal(log=log)
    return 0


def cmd_evaluate(args) -> int:
    from stroke_exp.config import SETTING_COHORTS, results_dir_for
    from stroke_exp.data import load_cohort
    from stroke_exp.evaluation import run_clinical

    main = None if args.setting == "R" else _main_method_of_r()
    run_clinical(results_dir_for(args.setting), n_boot=args.n_boot, log=log,
                 cohort=load_cohort(SETTING_COHORTS[args.setting]).df, main_method=main)
    return 0


def cmd_horizons(args) -> int:
    from stroke_exp.report import write_horizons

    write_horizons(log=log)
    return 0


def cmd_analyze(args) -> int:
    from stroke_exp import analysis

    for what in args.what.split(","):
        getattr(analysis, f"run_{what}")(device=args.device, log=log)
    return 0


def cmd_explain(args) -> int:
    from stroke_exp import explain

    for what in args.what.split(","):
        getattr(explain, f"run_{what}")(device=args.device, log=log)
    return 0


def cmd_supplement(args) -> int:
    from stroke_exp import supplement

    for what in args.what.split(","):
        getattr(supplement, f"run_{what}")(log=log)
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
    t.add_argument("--setting", default="R", help="R (default), S6, S12 or S24")
    t.add_argument("--split", default="cv", help="cv (default) or temporal (E7)")
    ei = sub.add_parser("eicu", help="eICU predictions of trained models from their checkpoints")
    ei.add_argument("--exp", required=True)
    ei.add_argument("--folds", default="")
    ei.add_argument("--seed", type=int, default=0)
    ei.add_argument("--device", default="cuda")
    ei.add_argument("--force", action="store_true")
    sg = sub.add_parser("stage", help="copy a text store to RAM (or --drop the copy)")
    sg.add_argument("--encoder", required=True)
    sg.add_argument("--variant", default="both")
    sg.add_argument("--cohorts", default="mimic_stroke,eicu_stroke")
    sg.add_argument("--drop", action="store_true")
    rp = sub.add_parser("report")
    rp.add_argument("--setting", default="R")
    rp.add_argument("--split", default="cv")
    ev = sub.add_parser("evaluate", help="E4/E8 from saved predictions (CPU)")
    ev.add_argument("--n-boot", type=int, default=500)
    ev.add_argument("--setting", default="R")
    sub.add_parser("horizons", help="R and the strict settings side by side")
    sub.add_parser("temporal", help="cross-validation and the temporal split side by side (E7)")
    a = sub.add_parser("analyze")
    a.add_argument("--what", default="subgroups,shap,attention")
    a.add_argument("--device", default="cuda")
    x = sub.add_parser("explain", help="step 7 explanations E10-E13 (specs/03)")
    x.add_argument("--what", default="modality,tabular,text,cases")
    x.add_argument("--device", default="cuda")
    s = sub.add_parser("supplement", help="supplement material: predictors, flow, analysis sets, eICU hospitals, "
                                           "hyperparameters (specs/03)")
    s.add_argument("--what", default="predictors,flow,sets,sites,hyper")
    args = p.parse_args(argv)
    return {"encode": cmd_encode, "stage": cmd_stage, "train": cmd_train, "report": cmd_report,
            "evaluate": cmd_evaluate, "horizons": cmd_horizons, "temporal": cmd_temporal, "eicu": cmd_eicu,
            "analyze": cmd_analyze, "explain": cmd_explain, "supplement": cmd_supplement}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

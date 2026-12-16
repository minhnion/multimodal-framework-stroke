"""Build the stroke cohorts from raw MIMIC-IV / MIMIC-IV-Note / eICU-CRD.

    python data-builder/build.py mimic
    python data-builder/build.py eicu
    python data-builder/build.py all --raw-root /path/to/physionet.org/files
    python data-builder/build.py views     # strict views and temporal split, from the built MIMIC cohort

Outputs go to <out-root>/<mimic_stroke|eicu_stroke>/; see data-builder/README.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stroke_data import eicu, mimic, views  # noqa: E402
from stroke_data.config import (  # noqa: E402
    CATEGORICAL_FEATURES, DEFAULT_RAW_ROOT, N_FOLDS, NUMERIC_FEATURES, SPLIT_SEED, STRICT_HORIZONS,
    TEMPORAL_TEST_PERIODS, VAL_FRACTION, RawPaths)
from stroke_data.io import Cache, log  # noqa: E402
from stroke_data.report import cohort_stats, to_markdown, validate  # noqa: E402
from stroke_data.splits import make_splits, temporal_split  # noqa: E402

REPO = HERE.parent


def write_outputs(df, flow, out_dir: Path, name: str, with_splits: bool) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = None
    if with_splits:
        df = df.sort_values("hadm_id").reset_index(drop=True)
        df["fold"], splits = make_splits(df, "hadm_id", "stroke", "subject_id")
        (out_dir / "splits.json").write_text(json.dumps(
            {"n_folds": N_FOLDS, "val_fraction": VAL_FRACTION, "seed": SPLIT_SEED, "grouped_by": "subject_id",
             "folds": splits}))
    stats = cohort_stats(df, flow, splits)
    checks = validate(df, splits, require_text=with_splits)
    df.to_pickle(out_dir / "cohort.pkl")
    df.to_csv(out_dir / "cohort.csv", index=False)
    (out_dir / "feature_spec.json").write_text(json.dumps(
        {"id": "hadm_id", "group": "subject_id", "label": "stroke", "numeric": NUMERIC_FEATURES,
         "categorical": CATEGORICAL_FEATURES, "text": "text", "clinical_text": "clinical_text",
         "radiology_text": "rad_text", "fold": "fold" if with_splits else None}, indent=2))
    (out_dir / "build_report.json").write_text(json.dumps({"stats": stats, "checks": checks}, indent=2, default=str))
    (out_dir / "build_report.md").write_text(to_markdown(name, stats, checks))
    failed = [c for c in checks if not c["ok"]]
    for c in checks:
        log(f"check {'ok  ' if c['ok'] else 'FAIL'} {c['check']} {c['detail'] if not c['ok'] else ''}")
    log(f"{name}: {len(df):,} rows, {int(df.stroke.sum()):,} stroke -> {out_dir}")
    return not failed


def write_views(raw: RawPaths, cache: Cache, out_root: Path) -> bool:
    """Strict views mimic_strict<h> next to mimic_stroke, the temporal split of each, and a report.
    The views share the cohort's rows, order and folds (splits.json is copied)."""
    base_dir = out_root / "mimic_stroke"
    base = pd.read_pickle(base_dir / "cohort.pkl").reset_index(drop=True)
    log(f"views: base cohort {len(base):,} rows")
    chart = mimic.extract_chart(raw, base, cache)
    labs = mimic.extract_labs(raw, base, cache, keep_storetime=True)
    rad = mimic.extract_radiology(raw, base, cache)
    omr = mimic.omr_bmi(raw, base)
    dx = mimic.load_diagnoses(raw)
    strict = mimic.comorbidities_for(base, dx, raw, strict=True)
    current = mimic.comorbidities_for(base, dx, raw)
    built = {}
    for h in STRICT_HORIZONS:
        log(f"views: S{h}")
        built[h] = views.build_view(base, h, chart, labs, rad, omr, strict)
    checks = views.view_checks(base, built, current)
    stats = views.view_stats(base, built)
    split = temporal_split(base, "hadm_id", "stroke", "subject_id", "anchor_year_group", TEMPORAL_TEST_PERIODS)
    temporal = json.dumps({"kind": "temporal", "test_periods": list(TEMPORAL_TEST_PERIODS), "val_fraction": VAL_FRACTION,
                           "seed": SPLIT_SEED, "grouped_by": "subject_id", "folds": {"0": split}})
    (base_dir / "splits_temporal.json").write_text(temporal)
    for h, v in built.items():
        d = out_root / f"mimic_strict{h}"
        d.mkdir(parents=True, exist_ok=True)
        v.to_pickle(d / "cohort.pkl")
        for name in ("feature_spec.json", "splits.json"):
            (d / name).write_text((base_dir / name).read_text())
        (d / "splits_temporal.json").write_text(temporal)
    (out_root / "strict_views_report.json").write_text(json.dumps({"stats": stats, "checks": checks}, indent=2,
                                                                  default=str))
    (out_root / "strict_views_report.md").write_text(views.stats_markdown(stats, checks))
    for c in checks:
        log(f"check {'ok  ' if c['ok'] else 'FAIL'} {c['check']} {c['detail'] if not c['ok'] else ''}")
    n = {k: len(split[k]) for k in split}
    log(f"temporal split: {n}")
    return all(c["ok"] for c in checks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["mimic", "eicu", "all", "views"])
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "data" / "cache")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    raw = RawPaths(args.raw_root)
    cache = Cache(args.cache_dir, enabled=not args.no_cache)
    ok = True
    if args.source == "views":
        return 0 if write_views(raw, cache, args.out_root) else 1
    if args.source in ("mimic", "all"):
        df, flow = mimic.build(raw, cache)
        ok &= write_outputs(df, flow, args.out_root / "mimic_stroke", "MIMIC-IV stroke cohort", with_splits=True)
    if args.source in ("eicu", "all"):
        df, flow = eicu.build(raw, cache)
        ok &= write_outputs(df, flow, args.out_root / "eicu_stroke", "eICU stroke cohort (external test)",
                            with_splits=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Statistics and automatic checks for a built cohort."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    CLINICAL_PLACEHOLDER,
    NUMERIC_FEATURES,
    PLAUSIBLE_RANGES,
    RACE_GROUPS,
    RADIOLOGY_PLACEHOLDER,
)

# Header phrases that only appear in the parts of a discharge summary we drop.
LEAK_PHRASES = ["brief hospital course", "discharge diagnosis", "discharge medications", "discharge instructions",
                "discharge disposition", "discharge condition", "pertinent results"]


def _range_for(feature: str):
    for var in sorted(PLAUSIBLE_RANGES, key=len, reverse=True):
        if feature == var or feature.startswith(var + "_"):
            return PLAUSIBLE_RANGES[var]
    return None


def _words(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len()


def _dist(x: pd.Series) -> Dict:
    x = x.dropna()
    if x.empty:
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "median": round(float(x.median()), 3),
            "p25": round(float(x.quantile(0.25)), 3), "p75": round(float(x.quantile(0.75)), 3),
            "p95": round(float(x.quantile(0.95)), 3), "max": round(float(x.max()), 3)}


def cohort_stats(df: pd.DataFrame, flow: List[Dict], splits: Optional[Dict] = None) -> Dict:
    y = df.stroke
    by = {"all": df, "stroke": df[y == 1], "non_stroke": df[y == 0]}
    stats: Dict = {
        "flow": flow,
        "n_rows": int(len(df)),
        "n_patients": int(df.subject_id.nunique()),
        "n_stroke": int(y.sum()),
        "n_non_stroke": int((y == 0).sum()),
        "stroke_rate": round(float(y.mean()), 4),
        "alpha_pos": round(float(len(df) / (2 * y.sum())), 3) if y.sum() else None,
        "alpha_neg": round(float(len(df) / (2 * (y == 0).sum())), 3) if (y == 0).sum() else None,
        "stroke_subtype": df[y == 1].stroke_subtype.value_counts().to_dict(),
        "stroke_primary_share": round(float(df[y == 1].stroke_primary.mean()), 4) if y.sum() else None,
        "era": df.anchor_year_group.astype(str).value_counts().sort_index().to_dict(),
    }
    text = {}
    for k, g in by.items():
        text[k] = {
            "has_clinical": round(float(g.has_clinical.mean()), 4),
            "has_radiology": round(float(g.has_radiology.mean()), 4),
            "both": round(float(((g.has_clinical == 1) & (g.has_radiology == 1)).mean()), 4),
            "clinical_only": round(float(((g.has_clinical == 1) & (g.has_radiology == 0)).mean()), 4),
            "radiology_only": round(float(((g.has_clinical == 0) & (g.has_radiology == 1)).mean()), 4),
            "words_clinical": _dist(_words(g.clinical_text[g.has_clinical == 1])),
            "words_radiology": _dist(_words(g.rad_text[g.has_radiology == 1])),
            "words_model_text": _dist(_words(g.text)),
            "radiology_reports": _dist(g.rad_n_reports[g.has_radiology == 1].astype(float)),
        }
    stats["text"] = text
    num = {}
    for f in NUMERIC_FEATURES:
        num[f] = {k: {"missing": round(float(g[f].isna().mean()), 4), **_dist(g[f].astype(float))}
                  for k, g in by.items()}
    stats["numeric"] = num
    cat = {}
    for f in CATEGORICAL_FEATURES:
        cat[f] = {k: {"missing": round(float(g[f].isna().mean()), 4),
                      "values": {str(v): round(float(c), 4) for v, c in
                                 g[f].value_counts(normalize=True, dropna=True).sort_index().items()}}
                  for k, g in by.items()}
    stats["categorical"] = cat
    if splits:
        lab = df.set_index("hadm_id").stroke
        stats["folds"] = {
            k: {part: {"n": len(ids), "stroke_rate": round(float(lab.loc[ids].mean()), 4)} for part, ids in v.items()}
            for k, v in splits.items()
        }
    return stats


def validate(df: pd.DataFrame, splits: Optional[Dict] = None, require_text: bool = True) -> List[Dict]:
    checks: List[Dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    check("31 tabular features (23 numeric + 8 categorical)",
          len(NUMERIC_FEATURES) == 23 and len(CATEGORICAL_FEATURES) == 8
          and all(c in df.columns for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES))
    check("one row per admission", df.hadm_id.is_unique, f"duplicates={int(df.hadm_id.duplicated().sum())}")
    check("label is 0/1", set(df.stroke.unique()) <= {0, 1})
    check("subtype set exactly for strokes",
          bool(((df.stroke == 1) == (df.stroke_subtype != "none")).all()))
    bad = {}
    for f in NUMERIC_FEATURES:
        rng = _range_for(f)
        if rng is None:
            continue
        x = df[f].dropna()
        n_bad = int(((x < rng[0]) | (x > rng[1])).sum())
        if n_bad:
            bad[f] = n_bad
    check("numeric features inside plausible ranges", not bad, str(bad))
    check("race in fixed groups", set(df.race.dropna()) <= set(RACE_GROUPS), str(set(df.race.dropna())))
    check("gender is M/F/missing", set(df.gender.dropna()) <= {"M", "F"})
    flag_cols = [c for c in CATEGORICAL_FEATURES if c not in ("race", "gender")]
    check("flags are 0/1/missing", all(set(df[c].dropna().unique()) <= {0, 1} for c in flag_cols))
    check("model text format", bool(df.text.str.match(r"^clinical: .+ \[SEP\] radiology: .+$").all()))
    check("placeholder used exactly when a stream is missing",
          bool(((df.has_clinical == 0) == df.text.str.startswith(f"clinical: {CLINICAL_PLACEHOLDER} [SEP]")).all())
          and bool(((df.has_radiology == 0) == df.text.str.endswith(f"radiology: {RADIOLOGY_PLACEHOLDER}")).all()))
    check("no raw de-identification markers left", not df.text.str.contains("___", regex=False).any())
    if require_text:
        check("every row has clinical or radiology text", bool(((df.has_clinical + df.has_radiology) > 0).all()))
        rad = df[df.has_radiology == 1]
        late = rad[(rad.rad_last_time > rad.cutoff) | (rad.rad_first_time < rad.pre_icu_start)
                   | (rad.rad_last_storetime.notna() & (rad.rad_last_storetime > rad.cutoff))]
        check("radiology reports inside [pre-ICU start, ICU + 24 h]", late.empty, f"rows outside={len(late)}")
        leak = {p: int(df.clinical_text.str.contains(re.escape(p + ":")).sum()) for p in LEAK_PHRASES}
        n_leak = sum(leak.values())
        check("clinical text has no retrospective discharge sections", n_leak <= 0.001 * len(df), str(leak))
    if splits:
        seen = {}
        ok_disjoint, ok_groups = True, True
        sub = df.set_index("hadm_id").subject_id
        for k, part in splits.items():
            tr, va, te = set(part["train"]), set(part["val"]), set(part["test"])
            ok_disjoint &= not (tr & va or tr & te or va & te) and (tr | va | te) == set(df.hadm_id)
            for part_name, ids in (("train", tr), ("val", va), ("test", te)):
                s = set(sub.loc[list(ids)])
                seen.setdefault(k, {})[part_name] = s
            ok_groups &= not (seen[k]["train"] & seen[k]["test"] or seen[k]["val"] & seen[k]["test"]
                              or seen[k]["train"] & seen[k]["val"])
        tests = [set(p["test"]) for p in splits.values()]
        cover = set().union(*tests) == set(df.hadm_id) and sum(map(len, tests)) == len(df)
        check("splits: train/val/test disjoint and complete in every fold", ok_disjoint)
        check("splits: test folds partition the cohort", cover)
        check("splits: no patient in two parts of the same fold", ok_groups)
        rate = df.stroke.mean()
        lab = df.set_index("hadm_id").stroke
        worst = max(abs(lab.loc[p["test"]].mean() - rate) for p in splits.values())
        check("splits: fold stroke rate within 1 point of the cohort", worst < 0.01, f"max gap={worst:.4f}")
        vfrac = [len(p["val"]) / (len(p["val"]) + len(p["train"])) for p in splits.values()]
        check("splits: validation is about 12.5% of each training pool", all(0.10 < v < 0.15 for v in vfrac),
              str([round(v, 3) for v in vfrac]))
    return checks


def to_markdown(name: str, stats: Dict, checks: List[Dict]) -> str:
    lines = [f"# {name}", "", "## Cohort flow", "", "| Step | Rows |", "|---|---:|"]
    lines += [f"| {f['step']} | {f['n']:,} |" for f in stats["flow"]]
    lines += ["", "## Labels", "",
              f"- rows: {stats['n_rows']:,}, patients: {stats['n_patients']:,}",
              f"- stroke: {stats['n_stroke']:,} ({stats['stroke_rate']:.2%}), non-stroke: {stats['n_non_stroke']:,}",
              f"- class weights N/(2N_c): alpha_pos={stats['alpha_pos']}, alpha_neg={stats['alpha_neg']}",
              f"- stroke subtypes: {stats['stroke_subtype']}",
              f"- stroke code in first position: {stats['stroke_primary_share']}",
              f"- era: {stats['era']}", "", "## Text coverage", "",
              "| Group | clinical | radiology | both | clinical only | radiology only | words (clinical, median) "
              "| words (radiology, median) | words (model text, median / p95) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, t in stats["text"].items():
        lines.append(
            f"| {k} | {t['has_clinical']:.2%} | {t['has_radiology']:.2%} | {t['both']:.2%} | {t['clinical_only']:.2%}"
            f" | {t['radiology_only']:.2%} | {t['words_clinical'].get('median', '-')} "
            f"| {t['words_radiology'].get('median', '-')} | {t['words_model_text'].get('median', '-')} / "
            f"{t['words_model_text'].get('p95', '-')} |")
    lines += ["", "## Numeric features (median [p25, p75], missing)", "",
              "| Feature | stroke | non-stroke | missing stroke | missing non-stroke |", "|---|---|---|---:|---:|"]
    for f, v in stats["numeric"].items():
        s, n = v["stroke"], v["non_stroke"]
        fmt = lambda d: f"{d['median']} [{d['p25']}, {d['p75']}]" if d.get("n") else "-"
        lines.append(f"| {f} | {fmt(s)} | {fmt(n)} | {s['missing']:.1%} | {n['missing']:.1%} |")
    lines += ["", "## Categorical features (share by value)", "", "| Feature | stroke | non-stroke |", "|---|---|---|"]
    for f, v in stats["categorical"].items():
        fmt = lambda d: ", ".join(f"{k}: {x:.1%}" for k, x in d["values"].items()) + (
            f" (missing {d['missing']:.1%})" if d["missing"] else "")
        lines.append(f"| {f} | {fmt(v['stroke'])} | {fmt(v['non_stroke'])} |")
    if "folds" in stats:
        lines += ["", "## Folds", "", "| Fold | train | val | test | test stroke rate |", "|---|---:|---:|---:|---:|"]
        for k, v in stats["folds"].items():
            lines.append(f"| {k} | {v['train']['n']:,} | {v['val']['n']:,} | {v['test']['n']:,} | "
                         f"{v['test']['stroke_rate']:.2%} |")
    lines += ["", "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {'pass' if c['ok'] else 'FAIL'} | {c['detail']} |" for c in checks]
    return "\n".join(lines) + "\n"

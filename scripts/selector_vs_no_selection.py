#!/usr/bin/env python3
"""Contrast every feature selector against doing no selection at all.

`selector_ranking_stats.py` orders the four selectors against each other. It
cannot answer the question the manuscript actually asks of them -- whether any
of them beats keeping the whole matrix -- because `run_selector_ablation` has
no "no selection" arm. That arm already exists, in a different artefact: the
block ablation's `full` variant is the same learner on the same 5,511 columns
under the same grouped CV. This script joins the two and does the paired
arithmetic once, into an artefact, so Supplementary Table 3 and the prose
quote a file instead of a derivation nobody can re-run.

**What makes the pairing legitimate, and what does not.**

Both callers build their folds with the same helper:

  * `scripts/ablation_by_block.py` -> `make_grouped_cv(df, group_col=scaffold,
    n_splits=3, seed=s, shuffle=True)`
  * `cancerag.ml.feature_selection.run_selector_ablation` -> the identical
    call, with `group_col="scaffold"` fixed in the module

`make_grouped_cv(shuffle=True)` permutes the unique group labels under `seed`
and assigns them greedily, so it is deterministic given the seed and the
frame's rows: same seed, same partition, in either caller. The five seeds
`run_selector_ablation` sweeps by default are the block ablation's first five,
chosen so the two would line up.

Two caveats, both reported rather than assumed away:

1. `ablation_by_block.py` resolves its scaffold column as `murcko_scaffold` if
   present, else `scaffold`, while `run_selector_ablation` always uses
   `scaffold`. On a dataset carrying both the two would silently partition on
   different columns, and the pairing would be a fiction. `--verify-folds`
   (on by default) rebuilds the partition from the dataset and checks the fold
   sizes the block ablation recorded, which fails loudly if that ever happens.
2. The block meta is the only place its arm names its learner, and the
   selectors' side is then picked to match -- so a wrong name there is
   internally consistent and would silently contrast one learner against
   another. It is cross-checked against `selection_decision.json`, the
   independent record `ablation_by_block.py` derives that name from. Where
   that file is absent the meta stands uncorroborated and
   `learner_cross_checked: false` says so.
3. The selector artefact records no fold sizes, so its side of the pairing
   cannot be verified from the artefact -- only from the shared code path
   above. The meta file says so in `selector_folds_verified: false`, and it
   stays false until `run_selector_ablation` records `n_test` per fit.

Outputs, in `--output-dir`:

``selector_vs_no_selection.csv``
    One row per (scope, selector): the no-selection mean over the shared
    seeds, the selector's mean, the number of columns it kept, and the paired
    per-seed delta with a two-sided 95% t interval. `delta_excludes_zero` is
    the only column that licenses a sentence about selection helping or
    hurting.

``selector_vs_no_selection.meta.json``
    Inputs with their sha256, the seeds actually shared, the regime, the
    learner, and the fold-verification result.

Run:
    PYTHONPATH=src python scripts/selector_vs_no_selection.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

try:
    # Run as `python scripts/selector_vs_no_selection.py`, which puts
    # `scripts/` itself on sys.path.
    from selector_ranking_stats import ci95, unmeasured_cells
except ImportError:
    # Imported as `scripts.selector_vs_no_selection` -- under pytest, or via
    # `python -m`. The interval and the refusal grounds are shared with the
    # ranking script on purpose; see `unmeasured_cells`.
    from scripts.selector_ranking_stats import ci95, unmeasured_cells

DEFAULT_ABLATION_DIR = Path("data/processed/ml_models/selector_ablation_shuffled")
DEFAULT_BLOCK_DIR = Path("data/processed/ml_models/extras_locked")
DEFAULT_DATASET = Path("data/processed/ml_ready_dataset.parquet")
DEFAULT_SELECTION_DECISION = Path("data/processed/ml_models/selection_decision.json")

# Fewer than this and the t interval is wider than the effect it is meant to
# bound; a "delta within noise" reported on two seeds says nothing.
MIN_SHARED_SEEDS = 3

COLUMNS = [
    "scope", "selector", "n_seeds",
    "no_selection_n_features", "no_selection_mean", "no_selection_sd",
    "selector_n_features_median", "selector_n_features_min",
    "selector_n_features_max", "selector_n_features_fixed", "narrowing_fold",
    "selector_mean", "selector_sd",
    "delta", "delta_sd", "delta_ci95_lo", "delta_ci95_hi",
    "delta_excludes_zero",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_block_folds(
    dataset: Path, folds: pd.DataFrame, regime: str, seeds: list[int], n_folds: int
) -> list[str]:
    """Rebuild the block ablation's partition and check the sizes it recorded.

    Returns one sentence per mismatch, empty when every fold reproduces. A
    mismatch means the recorded `full` arm was not computed on the folds this
    script believes the selectors saw, so no delta against it is paired.
    """
    from cancerag.ml.preprocessing import make_grouped_cv  # heavy import

    df = pd.read_parquet(dataset, columns=["scaffold"])
    problems: list[str] = []
    for seed in seeds:
        splits = make_grouped_cv(df, group_col="scaffold", n_splits=n_folds,
                                 seed=seed, shuffle=True)
        if len(splits) != n_folds:
            problems.append(f"seed {seed}: rebuilt {len(splits)} folds, "
                            f"artefact records {n_folds}.")
            continue
        rec = folds[(folds.split == regime) & (folds.variant == "full")
                    & (folds.seed == seed)].set_index("fold")
        for fold, (_, test_idx) in enumerate(splits):
            if fold not in rec.index:
                problems.append(f"seed {seed} fold {fold}: absent from the "
                                "recorded full arm.")
                continue
            recorded = int(rec.loc[fold, "n_test"])
            if recorded != len(test_idx):
                problems.append(
                    f"seed {seed} fold {fold}: rebuilt {len(test_idx)} test "
                    f"rows, artefact records {recorded}.")
    return problems


def contrast(
    no_sel: pd.Series, sel_wide: pd.DataFrame, n_feat: pd.DataFrame,
    scope: str, n_features_full: int,
) -> pd.DataFrame:
    """Paired per-seed delta of each selector against the no-selection arm."""
    rows = []
    for selector in sorted(sel_wide.columns):
        paired = pd.concat(
            [sel_wide[selector].rename("sel"), no_sel.rename("none")],
            axis=1, join="inner").dropna()
        d = paired.sel - paired.none
        lo, hi = ci95(d)
        feat = n_feat.loc[selector] if selector in n_feat.index else None
        med = float(feat["median"]) if feat is not None else float("nan")
        rows.append({
            "scope": scope, "selector": selector, "n_seeds": len(d),
            "no_selection_n_features": n_features_full,
            "no_selection_mean": float(paired.none.mean()),
            "no_selection_sd": float(paired.none.std(ddof=1)),
            "selector_n_features_median": med,
            "selector_n_features_min": (float(feat["min"]) if feat is not None
                                        else float("nan")),
            "selector_n_features_max": (float(feat["max"]) if feat is not None
                                        else float("nan")),
            # A selector asked for k columns and given k every time is a fixed
            # k, not a median of one; the prose says "fixed 200" for exactly
            # this reason and should not have to guess.
            "selector_n_features_fixed": bool(
                feat is not None and feat["min"] == feat["max"]),
            "narrowing_fold": (n_features_full / med
                               if med and not math.isnan(med)
                               else float("nan")),
            "selector_mean": float(paired.sel.mean()),
            "selector_sd": float(paired.sel.std(ddof=1)),
            "delta": float(d.mean()),
            "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
            "delta_ci95_lo": lo, "delta_ci95_hi": hi,
            # Straddling zero means this design cannot tell selection apart
            # from no selection, however far apart the two means look.
            "delta_excludes_zero": bool(lo > 0 or hi < 0) if len(d) > 1 else False,
        })
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("delta", ascending=False).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-csv", type=Path,
                    default=DEFAULT_ABLATION_DIR / "selector_ablation_seeds.csv",
                    help="per-(selector, model, seed) scores from "
                         "run_selector_ablation (default: %(default)s)")
    ap.add_argument("--long-csv", type=Path,
                    default=DEFAULT_ABLATION_DIR / "selector_ablation_long.csv",
                    help="per-fit scores, audited for fallbacks and "
                         "collisions and read for column counts")
    ap.add_argument("--folds-csv", type=Path,
                    default=DEFAULT_BLOCK_DIR / "ablation_by_block_folds.csv",
                    help="per-fold scores from ablation_by_block.py; its "
                         "`full` variant is the no-selection arm")
    ap.add_argument("--block-meta", type=Path,
                    default=DEFAULT_BLOCK_DIR / "ablation_by_block.meta.json")
    ap.add_argument("--selection-decision", type=Path, default=None,
                    help="selection_decision.json, against which the block "
                         "meta's learner is cross-checked. Defaults to the "
                         "path that meta names, else "
                         f"{DEFAULT_SELECTION_DECISION}.")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--regime", default="scaffold_grouped",
                    help="CV regime to contrast under (default: %(default)s). "
                         "Must be one the selector ablation also ran.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_ABLATION_DIR)
    ap.add_argument(
        "--verify-folds", action=argparse.BooleanOptionalAction, default=True,
        help="Rebuild the grouped partition from the dataset and check the "
             "fold sizes the block ablation recorded (default: on). Off, the "
             "pairing rests on the shared code path alone and the meta file "
             "records that it was not checked.")
    args = ap.parse_args(argv)

    for p in (args.seeds_csv, args.long_csv, args.folds_csv, args.block_meta):
        if not p.exists():
            print(f"[error] {p} is missing; nothing to contrast.", file=sys.stderr)
            return 1

    seeds = pd.read_csv(args.seeds_csv)
    long = pd.read_csv(args.long_csv)
    folds = pd.read_csv(args.folds_csv)
    meta = json.loads(args.block_meta.read_text())

    problems = unmeasured_cells(long)
    if problems:
        for p in problems:
            print(f"[error] {p} Refusing to contrast.", file=sys.stderr)
        return 1

    model = meta.get("model")
    if not model:
        print(f"[error] {args.block_meta} names no model, so the "
              "no-selection arm's learner is unknown.", file=sys.stderr)
        return 1
    if model not in set(seeds.model):
        print(f"[error] the no-selection arm is {model!r} but the selector "
              f"ablation covers {sorted(set(seeds.model))}; a delta between "
              "two learners is not a selection effect.", file=sys.stderr)
        return 1

    # The meta is the only place the block arm names its learner, and the
    # selectors' side is chosen from it -- so a wrong name there is internally
    # consistent and silently contrasts one learner against another. The block
    # ablation derives that name from `selection_decision.json`, which is an
    # independent record of it, so cross-check the two. Without this, naming
    # any learner the selector sweep happens to cover is undetectable.
    decision_path = args.selection_decision
    if decision_path is None:
        named = meta.get("selection_decision")
        decision_path = Path(named) if named else DEFAULT_SELECTION_DECISION
    learner_cross_checked = False
    if decision_path.exists():
        chosen = json.loads(decision_path.read_text()).get("chosen")
        if chosen and chosen != model:
            print(f"[error] {args.block_meta} says the no-selection arm is "
                  f"{model!r}, but {decision_path} records the selected "
                  f"learner as {chosen!r}. One of the two is wrong, and a "
                  "delta across learners is not a selection effect.",
                  file=sys.stderr)
            return 1
        learner_cross_checked = bool(chosen)

    # Both sides must be shuffled grouped folds. Unshuffled GroupKFold ignores
    # its seed, so one side would be a single partition fitted N times and the
    # per-seed pairing would be arithmetic over nothing (HAL-6168).
    if not meta.get("grouped_cv_shuffle"):
        print(f"[error] {args.block_meta} reports grouped_cv_shuffle="
              f"{meta.get('grouped_cv_shuffle')!r}: its grouped folds are one "
              "fixed partition, so a per-seed pairing against it is not "
              "paired.", file=sys.stderr)
        return 1
    summary_csv = args.seeds_csv.with_name("selector_ablation_summary.csv")
    if summary_csv.exists():
        shuffled = pd.read_csv(summary_csv).get("shuffle_folds")
        if shuffled is not None and not bool(shuffled.all()):
            print(f"[error] {summary_csv} reports shuffle_folds=False: the "
                  "selector arm re-fitted one partition, so its seeds are "
                  "not a resampling spread.", file=sys.stderr)
            return 1

    n_folds_block = int(meta.get("folds", 0))
    n_folds_sel = int(long.fold.nunique())
    if n_folds_block != n_folds_sel:
        print(f"[error] the no-selection arm used {n_folds_block} folds and "
              f"the selectors {n_folds_sel}; those are different splits, not "
              "a pairing.", file=sys.stderr)
        return 1

    regimes = sorted(set(folds.split))
    if args.regime not in regimes:
        print(f"[error] regime {args.regime!r} is not in {args.folds_csv} "
              f"({regimes}).", file=sys.stderr)
        return 1

    full = folds[(folds.split == args.regime) & (folds.variant == "full")]
    if full.empty:
        print(f"[error] {args.folds_csv} has no `full` variant under "
              f"{args.regime!r}, so there is no no-selection arm.",
              file=sys.stderr)
        return 1
    dup = full.groupby(["seed", "fold"]).size()
    if (dup > 1).any():
        print(f"[error] {args.folds_csv} records the `full` arm more than "
              f"once for {int((dup > 1).sum())} (seed, fold) pairs; which row "
              "is the measurement is ambiguous.", file=sys.stderr)
        return 1

    n_features_full = int(full.n_features.iloc[0])
    if full.n_features.nunique() != 1:
        print(f"[error] the `full` arm reports "
              f"{sorted(set(full.n_features))} columns across folds; it is "
              "not one unselected matrix.", file=sys.stderr)
        return 1
    declared = meta.get("n_features_full")
    if declared is not None and int(declared) != n_features_full:
        print(f"[error] {args.block_meta} declares {declared} full columns "
              f"and {args.folds_csv} records {n_features_full}.",
              file=sys.stderr)
        return 1

    sel = seeds[seeds.model == model]
    shared = sorted(set(sel.seed) & set(full.seed))
    if len(shared) < MIN_SHARED_SEEDS:
        print(f"[error] the two arms share {len(shared)} seed(s) "
              f"({shared}); at least {MIN_SHARED_SEEDS} are needed for an "
              f"interval. Selectors ran {sorted(set(sel.seed))}, the "
              f"no-selection arm {sorted(set(full.seed))}.", file=sys.stderr)
        return 1

    fold_check: list[str] = []
    if args.verify_folds:
        if not args.dataset.exists():
            print(f"[error] --verify-folds needs {args.dataset}, which is "
                  "missing. Pass --no-verify-folds to contrast on the shared "
                  "code path alone, and the meta file will say so.",
                  file=sys.stderr)
            return 1
        ds_sha = sha256(args.dataset)
        declared_sha = meta.get("dataset_sha256")
        if declared_sha and declared_sha != ds_sha:
            print(f"[error] {args.block_meta} was computed on dataset "
                  f"{declared_sha[:12]} but {args.dataset} is now "
                  f"{ds_sha[:12]}; the folds cannot be rebuilt from it.",
                  file=sys.stderr)
            return 1
        fold_check = verify_block_folds(
            args.dataset, folds, args.regime, shared, n_folds_block)
        if fold_check:
            for p in fold_check:
                print(f"[error] fold mismatch: {p}", file=sys.stderr)
            print("[error] the no-selection arm's folds do not reproduce, so "
                  "no delta against it is paired. Refusing to contrast.",
                  file=sys.stderr)
            return 1

    no_sel = (full[full.seed.isin(shared)]
              .groupby("seed").macro_f1.mean().sort_index())
    sel_wide = (sel[sel.seed.isin(shared)]
                .pivot(index="seed", columns="selector", values="macro_f1")
                .sort_index())
    n_feat = (long[(long.model == model) & long.seed.isin(shared)]
              .groupby("selector").n_features_selected
              .agg(["median", "min", "max"]))

    out = contrast(no_sel, sel_wide, n_feat, model, n_features_full)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "selector_vs_no_selection.csv", index=False)

    meta_out = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "regime": args.regime,
        "model": model,
        # False means the meta's learner stands uncorroborated: nothing else
        # records which learner the no-selection arm fitted.
        "learner_cross_checked": learner_cross_checked,
        "learner_cross_checked_against": (str(decision_path)
                                          if learner_cross_checked else None),
        "n_folds": n_folds_block,
        "seeds_shared": shared,
        "seeds_selector_arm": sorted(set(sel.seed)),
        "seeds_no_selection_arm": sorted(int(s) for s in set(full.seed)),
        "n_features_full": n_features_full,
        "replication_unit": "seed (one complete K-fold CV estimate each)",
        "pairing": ("both arms build folds with make_grouped_cv(group_col="
                    "'scaffold', n_splits=n_folds, seed=seed, shuffle=True), "
                    "which is deterministic given the seed"),
        "block_folds_verified": bool(args.verify_folds),
        "block_fold_mismatches": fold_check,
        # The selector artefact records no fold sizes, so its half of the
        # pairing rests on the shared code path and cannot be checked here.
        # This stays false until run_selector_ablation records n_test per fit.
        "selector_folds_verified": False,
        "inputs": {
            str(p): sha256(p) for p in
            (args.seeds_csv, args.long_csv, args.folds_csv, args.block_meta)
        },
    }
    if args.verify_folds:
        meta_out["inputs"][str(args.dataset)] = sha256(args.dataset)
    (args.output_dir / "selector_vs_no_selection.meta.json").write_text(
        json.dumps(meta_out, indent=2) + "\n")

    base = out.iloc[0]
    print(f"no selection ({args.regime}, full, {n_features_full} columns), "
          f"{model}, over {len(shared)} shared seeds {shared}: "
          f"{base.no_selection_mean:.4f} +/- {base.no_selection_sd:.4f}")
    print(f"\n{'selector':<14}{'columns':>18}{'macro-F1':>20}"
          f"{'delta vs no selection':>34}")
    for r in out.itertuples():
        med = r.selector_n_features_median
        if math.isnan(med):  # the selector scored but recorded no count
            kept = "unrecorded"
        elif r.selector_n_features_fixed:
            kept = f"fixed {int(med)}"
        else:
            kept = f"median {int(med)}"
        print(f"  {r.selector:<12}{kept:>18}"
              f"{r.selector_mean:>12.4f} +/- {r.selector_sd:.4f}"
              f"{r.delta:>+10.4f}  95% CI "
              f"[{r.delta_ci95_lo:+.4f}, {r.delta_ci95_hi:+.4f}]"
              f"  {'RESOLVED' if r.delta_excludes_zero else 'within noise'}")
    n_res = int(out.delta_excludes_zero.sum())
    gained = int((out.delta_excludes_zero & (out.delta > 0)).sum())
    print(f"\n{n_res} of {len(out)} selectors are resolved from no selection "
          f"at all; {gained} of those is an improvement.")
    if args.verify_folds:
        print(f"Folds: the no-selection arm's {len(shared)} x "
              f"{n_folds_block} partitions were rebuilt from "
              f"{args.dataset} and every fold size matches.")
    else:
        print("Folds: not verified (--no-verify-folds); the pairing rests on "
              "the shared make_grouped_cv call alone.")
    print("The selector arm records no fold sizes, so its half of the "
          "pairing is asserted from that shared call, not measured.")
    print(f"\nWritten to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

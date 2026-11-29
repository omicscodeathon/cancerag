"""The no-selection contrast, pinned — the arithmetic and the refusals.

The claim this script underwrites is that no selector beats keeping the whole
matrix. It is a *paired* claim: each selector's score is subtracted from the
no-selection score on the same seed, over the same folds. Everything that can
quietly break that pairing is a refusal here rather than a silently wrong
delta: a different learner on the two sides, a different fold count, an
unshuffled grouped partition on either side, too few seeds in common, or a
`full` arm whose folds no longer reproduce from the dataset.
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from scripts.selector_vs_no_selection import contrast, main, verify_block_folds

SEEDS = [42, 7, 13]
SELECTORS = {"keeps_many": 200, "keeps_few": 8}


# ---- fixtures -------------------------------------------------------------

def write_inputs(
    tmp_path,
    *,
    model="lightgbm",
    folds=2,
    regime="scaffold_grouped",
    shuffle=True,
    n_features_full=5511,
    seeds_selector=None,
    seeds_block=None,
    selector_scores=None,
    full_score=0.50,
    fallback=False,
    summary_shuffle=None,
    extra_models=(),
    meta_model=None,
    decision_chosen=None,
):
    """Lay out a minimal but structurally faithful pair of artefacts."""
    seeds_selector = SEEDS if seeds_selector is None else seeds_selector
    seeds_block = SEEDS if seeds_block is None else seeds_block
    selector_scores = selector_scores or {"keeps_many": 0.48, "keeps_few": 0.40}

    seeds_rows, long_rows = [], []
    for learner in (model, *extra_models):
        for sel, n_feat in SELECTORS.items():
            for seed in seeds_selector:
                seeds_rows.append((sel, learner, seed, selector_scores[sel]))
                for fold in range(folds):
                    long_rows.append((
                        sel, learner, seed, fold, selector_scores[sel], n_feat,
                        ("ImportError: boruta"
                         if (fallback and fold == 0) else None),
                        None,
                    ))
    seeds_csv = tmp_path / "selector_ablation_seeds.csv"
    pd.DataFrame(seeds_rows,
                 columns=["selector", "model", "seed", "macro_f1"]).to_csv(
        seeds_csv, index=False)
    long_csv = tmp_path / "selector_ablation_long.csv"
    pd.DataFrame(long_rows, columns=[
        "selector", "model", "seed", "fold", "macro_f1",
        "n_features_selected", "fallback_reason", "collides_with"]).to_csv(
        long_csv, index=False)

    if summary_shuffle is not None:
        pd.DataFrame(
            [(sel, model, 0.4, 0.01, folds, folds, 0, len(seeds_selector),
              summary_shuffle) for sel in SELECTORS],
            columns=["selector", "model", "mean", "std", "n", "n_not_fallback",
                     "n_collisions", "n_seeds", "shuffle_folds"],
        ).to_csv(tmp_path / "selector_ablation_summary.csv", index=False)

    fold_rows = []
    for seed in seeds_block:
        for fold in range(folds):
            for variant, n_feat in (("full", n_features_full),
                                    ("drop_both", n_features_full - 100)):
                fold_rows.append((regime, variant, seed, fold, n_feat,
                                  60, 30,
                                  full_score if variant == "full" else 0.45))
    folds_csv = tmp_path / "ablation_by_block_folds.csv"
    pd.DataFrame(fold_rows, columns=[
        "split", "variant", "seed", "fold", "n_features", "n_train",
        "n_test", "macro_f1"]).to_csv(folds_csv, index=False)

    # The learner the block arm claims is cross-checked against the record
    # ablation_by_block.py derives it from, so every fixture carries both.
    decision = tmp_path / "selection_decision.json"
    decision.write_text(json.dumps({"chosen": decision_chosen or model}))

    meta = tmp_path / "ablation_by_block.meta.json"
    meta.write_text(json.dumps({
        "model": meta_model or model, "folds": folds,
        "grouped_cv_shuffle": shuffle, "n_features_full": n_features_full,
        "selection_decision": str(decision),
    }))
    return seeds_csv, long_csv, folds_csv, meta


def run(tmp_path, paths, extra=()):
    seeds_csv, long_csv, folds_csv, meta = paths
    return main([
        "--seeds-csv", str(seeds_csv), "--long-csv", str(long_csv),
        "--folds-csv", str(folds_csv), "--block-meta", str(meta),
        "--output-dir", str(tmp_path / "out"), "--no-verify-folds", *extra,
    ])


# ---- the arithmetic -------------------------------------------------------

def no_sel_and_wide(no_sel_values, sel_values):
    no_sel = pd.Series(no_sel_values, name="macro_f1")
    wide = pd.DataFrame(sel_values)
    n_feat = pd.DataFrame(
        {"median": [200.0, 8.0], "min": [200.0, 4.0], "max": [200.0, 12.0]},
        index=["keeps_many", "keeps_few"])
    return no_sel, wide, n_feat


def test_delta_is_selector_minus_no_selection():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.50, 2: 0.52, 3: 0.48},
        {"keeps_many": {1: 0.45, 2: 0.47, 3: 0.43}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5511).iloc[0]
    # A selector that scores below the full matrix gets a negative delta, so
    # the sign in the prose reads as "selection cost us this much".
    assert row.delta == pytest.approx(-0.05)
    assert row.no_selection_mean == pytest.approx(0.50)
    assert row.selector_mean == pytest.approx(0.45)


def test_a_constant_gap_is_resolved_even_when_both_arms_wander():
    # Both arms swing over 0.3; the per-seed difference is exactly -0.05.
    # Unpaired that gap would vanish into the spread.
    base = {1: 0.20, 2: 0.55, 3: 0.35, 4: 0.50}
    no_sel, wide, n_feat = no_sel_and_wide(
        base, {"keeps_many": {s: v - 0.05 for s, v in base.items()}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5511).iloc[0]
    assert row.delta_sd == pytest.approx(0.0, abs=1e-12)
    assert row.delta_excludes_zero


def test_a_gap_that_swings_sign_across_seeds_is_within_noise():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50},
        {"keeps_many": {1: 0.90, 2: 0.10, 3: 0.85, 4: 0.15}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5511).iloc[0]
    assert not row.delta_excludes_zero


def test_only_seeds_present_in_both_arms_are_paired():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.50, 2: 0.50, 3: 0.50},
        {"keeps_many": {1: 0.45, 2: 0.45, 9: 0.00}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5511).iloc[0]
    assert row.n_seeds == 2
    assert row.delta == pytest.approx(-0.05)


def test_a_fixed_k_selector_is_marked_fixed_and_a_variable_one_is_not():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.5, 2: 0.5, 3: 0.5},
        {"keeps_many": {1: 0.4, 2: 0.4, 3: 0.4},
         "keeps_few": {1: 0.3, 2: 0.3, 3: 0.3}})
    out = contrast(no_sel, wide, n_feat, "lightgbm", 5511).set_index("selector")
    assert bool(out.loc["keeps_many", "selector_n_features_fixed"]) is True
    assert bool(out.loc["keeps_few", "selector_n_features_fixed"]) is False


def test_narrowing_is_the_full_matrix_over_the_median_kept():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.5, 2: 0.5, 3: 0.5}, {"keeps_many": {1: 0.4, 2: 0.4, 3: 0.4}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5600).iloc[0]
    assert row.narrowing_fold == pytest.approx(28.0)


def test_one_shared_seed_gives_no_interval_and_no_verdict():
    no_sel, wide, n_feat = no_sel_and_wide(
        {1: 0.50}, {"keeps_many": {1: 0.40}})
    row = contrast(no_sel, wide, n_feat, "lightgbm", 5511).iloc[0]
    assert math.isnan(row.delta_ci95_lo)
    assert bool(row.delta_excludes_zero) is False


# ---- what main writes -----------------------------------------------------

def test_main_writes_both_artefacts(tmp_path):
    assert run(tmp_path, write_inputs(tmp_path)) == 0
    out = tmp_path / "out"
    df = pd.read_csv(out / "selector_vs_no_selection.csv")
    assert set(df.selector) == set(SELECTORS)
    assert df.no_selection_mean.tolist() == pytest.approx([0.50, 0.50])
    # Ordered best-first, so the row the prose quotes first is row 0.
    assert list(df.selector) == ["keeps_many", "keeps_few"]
    meta = json.loads((out / "selector_vs_no_selection.meta.json").read_text())
    assert meta["seeds_shared"] == sorted(SEEDS)
    assert meta["model"] == "lightgbm"
    assert meta["n_features_full"] == 5511


def test_the_meta_never_claims_the_selector_folds_were_verified(tmp_path):
    """The selector artefact records no fold sizes, so this cannot be checked.

    Claiming it would be the exact failure the pairing guard exists to
    prevent: a verification that was never run reading as one that passed.
    """
    assert run(tmp_path, write_inputs(tmp_path)) == 0
    meta = json.loads(
        (tmp_path / "out" / "selector_vs_no_selection.meta.json").read_text())
    assert meta["selector_folds_verified"] is False


def test_skipping_the_fold_check_is_recorded_as_skipped(tmp_path):
    assert run(tmp_path, write_inputs(tmp_path)) == 0
    meta = json.loads(
        (tmp_path / "out" / "selector_vs_no_selection.meta.json").read_text())
    assert meta["block_folds_verified"] is False
    assert meta["block_fold_mismatches"] == []


def test_every_input_is_recorded_with_its_hash(tmp_path):
    paths = write_inputs(tmp_path)
    assert run(tmp_path, paths) == 0
    meta = json.loads(
        (tmp_path / "out" / "selector_vs_no_selection.meta.json").read_text())
    assert set(meta["inputs"]) == {str(p) for p in paths}
    assert all(len(h) == 64 for h in meta["inputs"].values())


# ---- the refusals ---------------------------------------------------------

def test_refuses_a_learner_the_selector_sweep_never_ran(tmp_path, capsys):
    paths = write_inputs(tmp_path, meta_model="catboost",
                         decision_chosen="catboost")
    assert run(tmp_path, paths) == 1
    assert "ablation covers" in capsys.readouterr().err


def test_refuses_when_the_meta_contradicts_the_selection_decision(
        tmp_path, capsys):
    """The hole the proof run found.

    Naming a learner the sweep happens to cover is internally consistent --
    the selectors' side is picked to match -- so the delta would silently be
    one learner against another. `selection_decision.json` is the independent
    record of which learner the block arm fitted, so the two must agree.
    """
    paths = write_inputs(tmp_path, extra_models=("random_forest",),
                         meta_model="random_forest",
                         decision_chosen="lightgbm")
    assert run(tmp_path, paths) == 1
    err = capsys.readouterr().err
    assert "records the selected learner as 'lightgbm'" in err


def test_a_missing_selection_decision_is_recorded_as_uncorroborated(tmp_path):
    paths = write_inputs(tmp_path)
    (tmp_path / "selection_decision.json").unlink()
    assert run(tmp_path, paths) == 0
    meta = json.loads(
        (tmp_path / "out" / "selector_vs_no_selection.meta.json").read_text())
    assert meta["learner_cross_checked"] is False
    assert meta["learner_cross_checked_against"] is None


def test_a_corroborated_learner_is_recorded_as_such(tmp_path):
    assert run(tmp_path, write_inputs(tmp_path)) == 0
    meta = json.loads(
        (tmp_path / "out" / "selector_vs_no_selection.meta.json").read_text())
    assert meta["learner_cross_checked"] is True
    assert meta["learner_cross_checked_against"].endswith(
        "selection_decision.json")


def test_refuses_an_unshuffled_no_selection_arm(tmp_path, capsys):
    # Unshuffled GroupKFold ignores its seed, so the "seeds" are one partition
    # fitted N times and the per-seed pairing is arithmetic over nothing.
    assert run(tmp_path, write_inputs(tmp_path, shuffle=False)) == 1
    assert "one fixed partition" in capsys.readouterr().err


def test_refuses_an_unshuffled_selector_arm(tmp_path, capsys):
    assert run(tmp_path, write_inputs(tmp_path, summary_shuffle=False)) == 1
    assert "shuffle_folds=False" in capsys.readouterr().err


def test_a_shuffled_selector_summary_is_accepted(tmp_path):
    assert run(tmp_path, write_inputs(tmp_path, summary_shuffle=True)) == 0


def test_refuses_a_different_fold_count(tmp_path, capsys):
    paths = write_inputs(tmp_path, folds=2)
    meta = paths[3]
    m = json.loads(meta.read_text())
    m["folds"] = 5
    meta.write_text(json.dumps(m))
    assert run(tmp_path, paths) == 1
    assert "different splits" in capsys.readouterr().err


def test_refuses_too_few_shared_seeds(tmp_path, capsys):
    paths = write_inputs(tmp_path, seeds_selector=[42, 7],
                         seeds_block=[42, 999])
    assert run(tmp_path, paths) == 1
    assert "share 1 seed" in capsys.readouterr().err


def test_refuses_a_regime_the_block_ablation_never_ran(tmp_path, capsys):
    assert run(tmp_path, write_inputs(tmp_path),
               extra=("--regime", "receptor_grouped")) == 1
    assert "is not in" in capsys.readouterr().err


def test_refuses_when_the_full_arm_is_recorded_twice(tmp_path, capsys):
    paths = write_inputs(tmp_path)
    folds_csv = paths[2]
    df = pd.read_csv(folds_csv)
    pd.concat([df, df[df.variant == "full"]]).to_csv(folds_csv, index=False)
    assert run(tmp_path, paths) == 1
    assert "more than" in capsys.readouterr().err


def test_refuses_when_the_full_arm_is_not_one_matrix(tmp_path, capsys):
    paths = write_inputs(tmp_path)
    folds_csv = paths[2]
    df = pd.read_csv(folds_csv)
    full = df.variant == "full"
    df.loc[df[full].index[0], "n_features"] = 4000
    df.to_csv(folds_csv, index=False)
    assert run(tmp_path, paths) == 1
    assert "not one unselected matrix" in capsys.readouterr().err


def test_refuses_when_the_meta_and_the_folds_disagree_on_the_full_width(
        tmp_path, capsys):
    paths = write_inputs(tmp_path)
    meta = paths[3]
    m = json.loads(meta.read_text())
    m["n_features_full"] = 2582
    meta.write_text(json.dumps(m))
    assert run(tmp_path, paths) == 1
    assert "declares 2582 full columns" in capsys.readouterr().err


def test_refuses_a_fallback_cell(tmp_path, capsys):
    # Shared with the ranking script: a cell that fell back is not a
    # measurement of the selector it is filed under.
    assert run(tmp_path, write_inputs(tmp_path, fallback=True)) == 1
    assert "fell back" in capsys.readouterr().err


def test_refuses_a_missing_input(tmp_path, capsys):
    paths = write_inputs(tmp_path)
    paths[2].unlink()
    assert run(tmp_path, paths) == 1
    assert "nothing to contrast" in capsys.readouterr().err


def test_refuses_the_fold_check_without_a_dataset(tmp_path, capsys):
    paths = write_inputs(tmp_path)
    seeds_csv, long_csv, folds_csv, meta = paths
    code = main([
        "--seeds-csv", str(seeds_csv), "--long-csv", str(long_csv),
        "--folds-csv", str(folds_csv), "--block-meta", str(meta),
        "--output-dir", str(tmp_path / "out"),
        "--dataset", str(tmp_path / "absent.parquet"),
    ])
    assert code == 1
    assert "--no-verify-folds" in capsys.readouterr().err


# ---- the fold check itself ------------------------------------------------

def scaffold_frame():
    # Six scaffolds of unequal size, so the greedy balanced assignment has
    # something to do and the fold sizes are not all identical.
    groups = (["s1"] * 5 + ["s2"] * 4 + ["s3"] * 3
              + ["s4"] * 2 + ["s5"] * 2 + ["s6"] * 1)
    return pd.DataFrame({"scaffold": groups})


def recorded_folds(dataset, seeds, n_folds, regime="scaffold_grouped"):
    from cancerag.ml.preprocessing import make_grouped_cv
    df = pd.read_parquet(dataset)
    rows = []
    for seed in seeds:
        splits = make_grouped_cv(df, group_col="scaffold", n_splits=n_folds,
                                 seed=seed, shuffle=True)
        for fold, (tr, te) in enumerate(splits):
            rows.append((regime, "full", seed, fold, 5511, len(tr), len(te), 0.5))
    return pd.DataFrame(rows, columns=[
        "split", "variant", "seed", "fold", "n_features", "n_train",
        "n_test", "macro_f1"])


def test_fold_check_passes_on_the_partition_the_helper_builds(tmp_path):
    ds = tmp_path / "ml_ready_dataset.parquet"
    scaffold_frame().to_parquet(ds)
    folds = recorded_folds(ds, SEEDS, 3)
    assert verify_block_folds(ds, folds, "scaffold_grouped", SEEDS, 3) == []


def test_fold_check_catches_a_partition_that_no_longer_reproduces(tmp_path):
    """The case this guard exists for: the two arms grouped on different
    columns, so the recorded `full` arm saw folds the selectors never did."""
    ds = tmp_path / "ml_ready_dataset.parquet"
    scaffold_frame().to_parquet(ds)
    folds = recorded_folds(ds, SEEDS, 3)
    folds.loc[0, "n_test"] = int(folds.loc[0, "n_test"]) + 1
    problems = verify_block_folds(ds, folds, "scaffold_grouped", SEEDS, 3)
    assert len(problems) == 1
    assert "artefact records" in problems[0]


def test_fold_check_reports_a_seed_the_full_arm_never_ran(tmp_path):
    ds = tmp_path / "ml_ready_dataset.parquet"
    scaffold_frame().to_parquet(ds)
    folds = recorded_folds(ds, SEEDS, 3)
    problems = verify_block_folds(
        ds, folds, "scaffold_grouped", [*SEEDS, 31337], 3)
    assert len(problems) == 3  # all three folds of the absent seed
    assert all("absent from the recorded full arm" in p for p in problems)

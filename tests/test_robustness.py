"""Testes de intervalos, McNemar e do relatório por seeds (source.robustness)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from source.infra_check import INFRA
from source.robustness import (
    FAMOUS,
    mcnemar_exact,
    real_name_strata,
    run,
    seed_summary,
    subsets,
    wilson,
)


def test_wilson_matches_known_values_and_never_leaves_zero_one() -> None:
    low, high = wilson(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))
    low, high = wilson(10, 10)
    assert high == pytest.approx(1.0) and low == pytest.approx(0.7225, abs=1e-4)


def test_mcnemar_exact_is_two_sided_binomial() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0


def test_subsets_split_real_names_from_lab_and_grafts_from_lab() -> None:
    table = {
        "domains": np.asarray(["a.atlas", "google.com", "x.atlas", "x.github.com"]),
        "scores": np.zeros(4),
        "labels": np.asarray([0, 0, 1, 1]),
        "profiles": np.asarray(["normal", "normal_tranco", "base32", "enxerto"]),
    }
    masks = subsets(table, {"google.com"})
    assert masks["normais_laboratorio"].tolist() == [True, False, False, False]
    assert masks["normais_tranco"].tolist() == [False, True, False, False]
    assert masks["normais_tranco_top1000"].tolist() == [False, True, False, False]
    assert masks["suspeitas_enxertadas"].tolist() == [False, False, False, True]


def test_seed_summary_ignores_the_v2_baseline() -> None:
    rows = [{"system": "lexical", "seed": s, "metric": "fpr", "subset": "t", "value": v}
            for s, v in (("42", 0.01), ("43", 0.03), ("v2", 0.99))]
    (summary,) = seed_summary(rows)
    assert summary["seeds"] == 2
    assert summary["mean"] == pytest.approx(0.02)
    assert summary["std"] == pytest.approx(np.std([0.01, 0.03], ddof=1))


def test_run_writes_aggregates_for_seeds_and_baseline(
    minimal_splits: Path, trained_models: dict[str, Path], tmp_path: Path
) -> None:
    models = tmp_path / "v3"
    models.mkdir()
    for mode, directory in trained_models.items():
        (models / f"{mode}-s42").symlink_to(directory)
    baseline = next(iter(trained_models.values())).parent
    output = tmp_path / "out"
    result = run(minimal_splits, models, baseline, output, ranking=None, bootstrap=20)
    assert {"robustness.csv", "seeds.csv", "mcnemar.csv", "famous.csv", "training.csv",
            "infra_check.csv"} <= {path.name for path in output.iterdir()}
    assert len(result["infra_check"]) == len(INFRA) * 6
    assert len(result["training"]) == 6
    for row in result["training"]:
        assert row["parameters"] > 0 and row["epochs"] >= row["best_epoch"] >= 1
    families = {row["subset"] for row in result["robustness"] if row["subset"].startswith("familia_")}
    assert families, "recall por família ausente"
    seeds = {row["seed"] for row in result["robustness"]}
    assert seeds == {"42", "v2", "base"}
    assert {row["system"] for row in result["robustness"]} >= {"entropy", "isolation_forest"}
    assert len(result["famous"]) == len(FAMOUS) * 6
    (pair,) = result["mcnemar"]
    assert 0.0 <= pair["p_value"] <= 1.0
    with (output / "robustness.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["metric"] in {"fpr", "recall"}:
                assert float(row["ci_low"]) <= float(row["value"]) <= float(row["ci_high"])


def test_real_name_strata_by_shape() -> None:
    domains = np.asarray(["google.com", "bbc.co.uk", "my-long-hyphen-name.com",
                          "xn--h-k9t.net", "abc123.com", "storagejsstrategiesfabulous.com"])
    strata = real_name_strata(domains)
    assert strata["reais_ate_14_caracteres"].tolist() == [True, True, False, True, True, False]
    assert strata["reais_2_ou_mais_hifens"].tolist() == [False, False, True, False, False, False]
    assert strata["reais_com_hifen"].tolist() == [False, False, True, False, False, False]
    assert strata["reais_punycode"].tolist() == [False, False, False, True, False, False]
    assert strata["reais_3_ou_mais_digitos"].tolist() == [False, False, False, False, True, False]
    assert strata["reais_3_ou_mais_rotulos"].tolist() == [False, True, False, False, False, False]
    assert strata["reais_30_ou_mais_caracteres"].tolist() == [False] * 5 + [True]

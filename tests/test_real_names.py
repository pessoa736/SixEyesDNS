"""Testes do dataset-v3 (nomes reais), com um ranking falso e splits mínimos."""

import csv
import json
import random
import re
from pathlib import Path

import pytest

from source.features import FEATURE_COLUMNS, extract_features
from source.real_names import (
    CAP_SHARE,
    brand,
    build,
    cap_profiles,
    check_disjoint,
    graft,
    auc,
    split_of,
    tld_only_auc,
)

FIELDS = ["query", *FEATURE_COLUMNS, "query_type", "family", "profile", "label", "seed"]


def lab_row(query: str, label: str = "normal", profile: str = "normal",
            family: str = "normal") -> dict[str, str]:
    features = {k: str(v) for k, v in extract_features(query, "A", family).items()}
    row = {key: features.get(key, "") for key in FIELDS}
    row.update(query_type="A", family=family, profile=profile, label=label, seed="42")
    return row


def write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def tiny(tmp_path: Path) -> tuple[Path, Path]:
    splits = tmp_path / "splits"
    splits.mkdir()
    for name, offset in (("train", 0), ("validation", 100), ("test", 200)):
        rows = [lab_row(f"web-{offset + i}.atlas") for i in range(40)]
        rows += [lab_row(f"meme-{offset + i}.viral", profile="normal_meme") for i in range(30)]
        rows += [lab_row(f"gojo-{offset + i}.jjk", profile="normal_jjk") for i in range(30)]
        rows += [lab_row(f"mzxw6ytb{offset + i}.cdn.atlas", "suspeita", "base32", "base32")
                 for i in range(20)]
        write(splits / f"{name}.csv", rows)
    ranking = tmp_path / "tranco.csv"
    names = [f"marca{i}.com" for i in range(300)] + ["www.marca1.com", "marca1.com.br",
                                                      "INVALIDO_.com", "x" * 70 + ".com"]
    ranking.write_text("".join(f"{i + 1},{d}\n" for i, d in enumerate(names)), encoding="utf-8")
    return splits, ranking


def test_brand_groups_subdomains_and_country_suffixes() -> None:
    assert brand("mail.google.com") == "google"
    assert brand("google.com.br") == "google"
    assert brand("bbc.co.uk") == "bbc"
    assert split_of("google.com") == split_of("mail.google.com.br")


def test_graft_swaps_only_the_zone_and_respects_the_window() -> None:
    assert graft("aen6dyl46u.eu-west.cdn.cobalto", "github.com") == "aen6dyl46u.eu-west.cdn.github.com"
    assert graft("x" * 60 + ".zona", "github.com") is None


def test_cap_keeps_each_profile_at_most_the_share_of_normals() -> None:
    rows = [lab_row(f"a{i}.atlas") for i in range(80)]
    rows += [lab_row(f"m{i}.viral", profile="normal_meme") for i in range(50)]
    kept, removed = cap_profiles(rows, extra_normals=20, rng=random.Random(0))
    memes = sum(1 for row in kept if row["profile"] == "normal_meme")
    normals = sum(1 for row in kept if row["label"] == "normal") + 20
    assert memes / normals <= CAP_SHARE + 1e-9
    assert removed["normal_meme"] == 50 - memes


def test_auc_matches_the_definition_with_ties() -> None:
    assert auc([False, True], [0.1, 0.9]) == 1.0
    assert auc([True, False], [0.1, 0.9]) == 0.0
    assert auc([False, True, False, True], [0.5, 0.5, 0.1, 0.9]) == 0.875


def test_tld_only_rule_catches_a_tunnel_suffix_and_not_a_mixed_tld() -> None:
    shortcut = [{"query": f"n{i}.com", "label": "normal"} for i in range(40)]
    shortcut += [{"query": f"s{i}.tunnel", "label": "suspeita"} for i in range(40)]
    assert tld_only_auc(shortcut, shortcut) == 1.0
    mixed = [{"query": f"n{i}.com", "label": "normal"} for i in range(40)]
    mixed += [{"query": f"s{i}.com", "label": "suspeita"} for i in range(40)]
    assert tld_only_auc(mixed, mixed) == 0.5


def test_build_mixes_real_names_without_leaking_brands(tiny: tuple[Path, Path],
                                                       tmp_path: Path) -> None:
    splits, ranking = tiny
    output = tmp_path / "v3"
    summary = build(splits, ranking, output, max_rank=1000)
    check_disjoint(output)
    assert summary["tranco"]["valid_domains"] == 302  # sem o inválido e o longo
    assert sum(info["real_domains"] for info in summary["splits"].values()) == 302
    assert summary["splits"]["train"]["grafted"] == 0
    assert summary["splits"]["test"]["grafted"] == 20
    for name in ("train", "validation", "test"):
        with (output / f"{name}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        normals = [row for row in rows if row["label"] == "normal"]
        for profile in ("normal_meme", "normal_jjk"):
            share = sum(row["profile"] == profile for row in normals) / len(normals)
            assert share <= CAP_SHARE + 1e-9
        for row in rows:  # features recalculadas para o nome novo
            expected = extract_features(row["query"])
            assert float(row["total_length"]) == expected["total_length"]
    assert not re.search(r"marca\d", json.dumps(summary))  # nenhum nome real no resumo
    assert 0 <= summary["tld_only_auc"]["v3_validation_to_test"] <= 1

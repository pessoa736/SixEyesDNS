"""Dataset-v3: os splits do dataset-v2 com nomes reais (Tranco) como normais.

Por que existe: treinados só com o vocabulário fictício do laboratório, os
autoencoders sinalizam 99,9% dos domínios populares (``source.external_check``).
O v3 acrescenta nomes reais aos normais **sem Docker**: o modelo vê só o nome
normalizado, e o laboratório reduziria ``<domínio>.test`` ao mesmo ``<domínio>``.

Regras, cada uma com um motivo:

* **Split por marca.** ``google.com`` e ``google.com.br`` caem no mesmo split
  (hash sha256 da etiqueta registrável), para o teste medir marcas nunca vistas.
* **Enxertos.** Na validação e no teste, cada suspeita do laboratório ganha uma
  cópia com a zona trocada por um domínio real do mesmo split. Sem isso, só os
  normais teriam TLD real e o TLD separaria as classes (o erro do ``.tunnel``).
* **Memes e JJK limitados.** Pedido do autor: ``normal_meme`` e ``normal_jjk``
  ficam com no máximo 5% dos normais de cada split, cada um.
* **Nada de nomes reais no Git.** Os splits vão para ``data/processed/v3/splits``
  (ignorado); só ``summary.json``, com contagens e o sha256 do ranking, é versionado.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .features import MAX_LENGTH, extract_features

SPLITS = ("train", "validation", "test")
TRANCO_LIST_ID = "JZW4Y"
TRANCO_SHA256 = "c18fa257ae75ba71e2be2d5285a70cbd48c05cad5025bd22102190099f3c69d1"
MAX_RANK = 30_000
# Até 60 caracteres: cabe na janela de 64 do modelo com folga para o PAD final.
MAX_REAL_LENGTH = 60
CAPPED_PROFILES = ("normal_meme", "normal_jjk")
CAP_SHARE = 0.05
SEED = 42
HOSTNAME = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+")
# Sufixos públicos de dois níveis mais comuns no topo do ranking. Heurística
# assumida: sem a Public Suffix List inteira, um ``x.co.uk`` raro pode virar a
# marca ``co``; o efeito é só juntar marcas no mesmo split, nunca vazar.
TWO_LEVEL_SUFFIXES = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.br", "gov.br", "org.br", "edu.br",
    "net.br", "com.au", "net.au", "edu.au", "gov.au", "co.jp", "ne.jp", "or.jp",
    "ac.jp", "co.in", "gov.in", "com.cn", "gov.cn", "com.tr", "gov.tr", "co.kr",
    "com.mx", "gob.mx", "com.ar", "gob.ar", "co.za", "com.sg", "com.tw", "com.hk",
    "co.id", "go.id", "ac.id", "com.vn", "com.my", "co.nz", "com.pk", "com.ng",
    "com.ua", "com.co", "com.pe", "com.ph", "co.th", "ac.th", "go.th", "com.eg",
    "com.sa", "co.il", "or.kr", "go.kr", "gov.pl", "com.pl", "edu.pl", "org.np",
})
SPLIT_OF_BUCKET = {**{b: "train" for b in range(6)}, 6: "validation", 7: "validation",
                   8: "test", 9: "test"}


def brand(domain: str) -> str:
    """Etiqueta registrável: ``mail.google.com.br`` -> ``google``."""
    labels = domain.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in TWO_LEVEL_SUFFIXES:
        return labels[-3]
    return labels[-2] if len(labels) >= 2 else labels[0]


def split_of(domain: str) -> str:
    """Split determinístico pela marca (60% treino, 20% validação, 20% teste)."""
    digest = hashlib.sha256(brand(domain).encode("utf-8")).hexdigest()
    return SPLIT_OF_BUCKET[int(digest, 16) % 10]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ranking(path: Path, max_rank: int = MAX_RANK) -> list[str]:
    """Domínios válidos e únicos até ``max_rank``, na ordem do ranking."""
    domains: list[str] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            if len(row) < 2 or not row[0].strip().isdigit():
                continue
            if int(row[0]) > max_rank:
                break
            domain = row[1].strip().rstrip(".").lower()
            if (
                domain not in seen
                and len(domain) <= MAX_REAL_LENGTH
                and HOSTNAME.fullmatch(domain)
            ):
                seen.add(domain)
                domains.append(domain)
    return domains


def feature_row(domain: str, template: dict[str, str], **metadata: str) -> dict[str, str]:
    """Linha no schema dos splits, com as features recalculadas para ``domain``."""
    features = {key: str(value) for key, value in extract_features(
        domain, metadata.get("query_type", "A"), metadata.get("family", "normal")
    ).items()}
    row = {key: features.get(key, "") for key in template}
    row.update(metadata)
    return row


def cap_profiles(
    rows: list[dict[str, str]], extra_normals: int, rng: random.Random
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Limita cada perfil de ``CAPPED_PROFILES`` a ``CAP_SHARE`` dos normais finais.

    Com N normais fora desses perfis (laboratório + nomes reais), o teto c de cada
    um resolve c = s * (N + 2c), ou seja c = s * N / (1 - 2s).
    """
    others = extra_normals + sum(
        1 for row in rows
        if row["label"] == "normal" and row.get("profile") not in CAPPED_PROFILES
    )
    cap = int(CAP_SHARE * others / (1 - len(CAPPED_PROFILES) * CAP_SHARE))
    removed: dict[str, int] = {}
    for profile in CAPPED_PROFILES:
        indices = [i for i, row in enumerate(rows) if row.get("profile") == profile]
        if len(indices) > cap:
            drop = set(rng.sample(indices, len(indices) - cap))
            removed[profile] = len(drop)
            rows = [row for i, row in enumerate(rows) if i not in drop]
    return rows, removed


def graft(query: str, real_domain: str) -> str | None:
    """Troca a última etiqueta (a zona) da suspeita por um domínio real."""
    payload = query.rsplit(".", 1)[0] if "." in query else query
    grafted = f"{payload}.{real_domain}"
    return grafted if len(grafted) <= MAX_LENGTH else None


def auc(labels: list[bool], scores: list[float]) -> float:
    """ROC-AUC por Mann-Whitney (empates contam meio), sem dependências."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("A AUC precisa das duas classes")
    rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def tld_only_auc(fit: list[dict[str, str]], evaluate: list[dict[str, str]]) -> float:
    """AUC de uma regra que olha só o TLD: taxa de suspeitas do TLD em ``fit``.

    Perto de 0,5, o TLD não separa as classes; perto de 1, é um atalho (no
    dataset-v1 o ``.tunnel`` daria 1,0).
    """
    counts: dict[str, list[int]] = {}
    for row in fit:
        tld = row["query"].rsplit(".", 1)[-1]
        counts.setdefault(tld, [0, 0])[row["label"] != "normal"] += 1
    prior = sum(row["label"] != "normal" for row in fit) / len(fit)
    scores = []
    for row in evaluate:
        normal, suspect = counts.get(row["query"].rsplit(".", 1)[-1], [0, 0])
        scores.append((suspect + prior) / (normal + suspect + 1))
    return auc([row["label"] != "normal" for row in evaluate], scores)


def build(splits_dir: Path, ranking: Path, output: Path, max_rank: int = MAX_RANK,
          seed: int = SEED) -> dict:
    """Monta os três splits do v3 e devolve o resumo (sem nomes reais)."""
    rng = random.Random(seed)
    real = read_ranking(ranking, max_rank)
    real_by_split = {name: [d for d in real if split_of(d) == name] for name in SPLITS}
    lab_domains: set[str] = set()
    tables: dict[str, list[dict[str, str]]] = {}
    fields: list[str] = []
    for name in SPLITS:
        with (splits_dir / f"{name}.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fields = list(reader.fieldnames or [])
            tables[name] = list(reader)
        lab_domains |= {row["query"] for row in tables[name]}

    summary: dict = {
        "dataset": "v3",
        "base": str(splits_dir),
        "tranco": {"list_id": TRANCO_LIST_ID, "file": ranking.name,
                   "sha256": file_sha256(ranking), "max_rank": max_rank,
                   "max_length": MAX_REAL_LENGTH, "valid_domains": len(real)},
        "rules": {"split": "sha256(marca) % 10: 0-5 treino, 6-7 validação, 8-9 teste",
                  "cap": f"{', '.join(CAPPED_PROFILES)} <= {CAP_SHARE:.0%} dos normais "
                         "de cada split, cada um",
                  "graft": "suspeitas da validação e do teste copiadas com a zona trocada "
                           "por um domínio real do mesmo split",
                  "seed": seed},
        "splits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    written: dict[str, list[dict[str, str]]] = {}
    for name in SPLITS:
        reals = [d for d in real_by_split[name] if d not in lab_domains]
        template = {key: "" for key in fields}
        rows, removed = cap_profiles(tables[name], len(reals), rng)
        rows = rows + [
            feature_row(d, template, query_type="A", family="normal",
                        profile="normal_tranco", label="normal", seed=str(seed))
            for d in reals
        ]
        grafted = 0
        if name != "train" and reals:
            anomalies = [row for row in tables[name] if row["label"] != "normal"]
            for index, row in enumerate(anomalies):
                new = graft(row["query"], reals[index % len(reals)])
                if new is None:
                    continue
                rows.append(feature_row(
                    new, template, query_type=row.get("query_type", "A"),
                    family=row.get("family", ""), profile="enxerto",
                    label=row["label"], seed=row.get("seed", str(seed)),
                ))
                grafted += 1
        rng.shuffle(rows)
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        profiles = Counter(f"{row['label']}/{row.get('profile', '')}" for row in rows)
        written[name] = rows
        summary["splits"][name] = {
            "rows": len(rows),
            "unique_domains": len({row["query"] for row in rows}),
            "real_domains": len(reals),
            "grafted": grafted,
            "removed_by_cap": removed,
            "rows_by_label_profile": dict(sorted(profiles.items())),
        }
    check_disjoint(output)
    base_validation = read_split(splits_dir / "validation.csv")
    base_test = read_split(splits_dir / "test.csv")
    summary["tld_only_auc"] = {
        "base_validation_to_test": round(tld_only_auc(base_validation, base_test), 4),
        "v3_validation_to_test": round(
            tld_only_auc(written["validation"], written["test"]), 4
        ),
    }
    return summary


def read_split(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def check_disjoint(output: Path) -> None:
    """Falha se um domínio ou uma marca real aparecer em mais de um split."""
    domains: dict[str, set[str]] = {}
    brands: dict[str, set[str]] = {}
    for name in SPLITS:
        with (output / f"{name}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        domains[name] = {row["query"] for row in rows}
        brands[name] = {brand(row["query"]) for row in rows if row.get("profile") == "normal_tranco"}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if domains[left] & domains[right]:
            raise AssertionError(f"Domínios repetidos entre {left} e {right}")
        if brands[left] & brands[right]:
            raise AssertionError(f"Marcas reais repetidas entre {left} e {right}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--ranking", type=Path, default=Path("data/external/tranco_top100k.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/v3/splits"))
    parser.add_argument("--summary", type=Path, default=Path("data/processed/v3/summary.json"))
    parser.add_argument("--max-rank", type=int, default=MAX_RANK)
    args = parser.parse_args()
    if not args.ranking.is_file():
        raise SystemExit(
            f"Ranking não encontrado em {args.ranking}: rode ./scripts/data/fetch-tranco.sh"
        )
    digest = file_sha256(args.ranking)
    if digest != TRANCO_SHA256:
        print(f"Aviso: sha256 do ranking ({digest[:12]}…) difere da lista {TRANCO_LIST_ID} usada.")
    summary = build(args.splits_dir, args.ranking, args.output, args.max_rank)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    for name, info in summary["splits"].items():
        print(f"{name:10s} {info['rows']:6d} linhas, {info['real_domains']:5d} nomes reais, "
              f"{info['grafted']:4d} enxertos, cortados {info['removed_by_cap']}")
    print(f"Resumo em {args.summary}; splits em {args.output} (fora do Git)")


if __name__ == "__main__":
    main()

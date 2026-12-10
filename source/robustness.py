"""Intervalos, seeds e nomes reais: o que a tabela principal não mostra.

``source.evaluate`` mede cada checkpoint num split. Este módulo responde às
perguntas que sobram quando os nomes reais entram (dataset-v3):

* **Por subconjunto:** FPR nos normais do laboratório, nos nomes reais (Tranco,
  marcas nunca vistas) e no top-1000 do ranking; recall nas suspeitas do
  laboratório e nas enxertadas sob domínios reais. Cada taxa sai com o
  intervalo de Wilson de 95%, por domínio único.
* **Sem limiar:** ROC-AUC, PR-AUC e pAUC até FPR 1% (padronizada, McClish),
  com intervalo por bootstrap de domínios; recall a FPR fixa (0,1% e 1%), com o
  limiar tirado da validação.
* **Operação:** alertas por 10 mil consultas em prevalências realistas.
* **Seeds:** média e desvio entre as seeds de cada arquitetura.
* **Pareado:** McNemar exato entre CharAE e HybridAE da mesma seed.
* **Antes × depois:** os checkpoints do v2 aplicados ao mesmo teste, com o
  limiar gravado neles.

Tudo é calculado por domínio único (score médio das linhas do domínio), o nível
em que um analista revisaria alertas. Só contagens e taxas são gravadas; nenhum
nome do ranking vai para os CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .baselines import IsolationForestBaseline, entropy_scores
from .features import extract_features
from .infra_check import infra_rows
from .scoring import (
    LoadedModel,
    anomaly_labels,
    collapse_by_domain,
    load_checkpoint,
    percentile_threshold,
    read_rows,
)

Z95 = 1.959963984540054
FIXED_FPRS = (0.001, 0.01)
# Corte calibrado só nos nomes reais da validação: a comparação com os baselines
# que vale fora do laboratório (o P99 de cada sistema mistura os normais do lab).
REAL_FPRS = (0.001, 0.005, 0.01)
PREVALENCES = (0.001, 0.01)
BOOTSTRAP = 1000
SEED = 42
TOP_RANK = 1000
MODEL_DIR = re.compile(r"^(lexical|hybrid|semantic)-s(\d+)$")
FAMOUS = (
    "google.com", "www.google.com", "youtube.com", "facebook.com", "github.com",
    "wikipedia.org", "pt.wikipedia.org", "netflix.com", "ufrn.br", "sigaa.ufrn.br",
    "gov.br", "mail.google.com", "fonts.gstatic.com", "s3.amazonaws.com",
    "web.whatsapp.com", "api.openai.com", "chat.openai.com", "discord.com",
    "steamcommunity.com", "outlook.office365.com",
)


def wilson(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Intervalo de Wilson para uma proporção; não cola em 0 nem em 1 como o de Wald."""
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    # Nos extremos o limite é exato (0 ou 1); a conta em ponto flutuante deixaria
    # resíduos como 1e-17 do lado errado do valor observado.
    low = 0.0 if successes == 0 else max(0.0, min(p, centre - half))
    high = 1.0 if successes == total else min(1.0, max(p, centre + half))
    return (low, high)


def mcnemar_exact(b: int, c: int) -> float:
    """p bilateral exato de McNemar: binomial(b + c, 1/2) nos pares discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def domain_table(rows: list[dict[str, str]], scores: np.ndarray) -> dict[str, np.ndarray]:
    """Uma entrada por domínio: score médio, rótulo e perfil."""
    domains, collapsed, labels = collapse_by_domain(
        [row["query"] for row in rows], np.asarray(scores, dtype=float), anomaly_labels(rows)
    )
    profile_of = {row["query"]: row.get("profile") or row.get("family", "") for row in rows}
    family_of = {row["query"]: row.get("family") or row.get("profile", "") for row in rows}
    return {
        "domains": np.asarray(domains),
        "scores": collapsed,
        "labels": labels,
        "profiles": np.asarray([profile_of[d] for d in domains]),
        "families": np.asarray([family_of[d] for d in domains]),
    }


def real_name_strata(domains: np.ndarray) -> dict[str, np.ndarray]:
    """Estratos dos nomes reais pela forma do nome (comprimento, dígitos, hífen, punycode)."""
    names = [str(d) for d in domains]
    length = np.asarray([len(d) for d in names])
    puny = np.asarray(["xn--" in d for d in names])
    # Hífen só fora do punycode, que sempre tem "--".
    hyphens = np.asarray([0 if p else d.split(".")[0].count("-") for d, p in zip(names, puny)])
    return {
        "reais_ate_14_caracteres": length < 15,
        "reais_15_a_19_caracteres": (length >= 15) & (length < 20),
        "reais_20_a_29_caracteres": (length >= 20) & (length < 30),
        "reais_30_ou_mais_caracteres": length >= 30,
        "reais_3_ou_mais_digitos": np.asarray([sum(c.isdigit() for c in d) >= 3 for d in names]),
        "reais_com_hifen": hyphens >= 1,
        "reais_2_ou_mais_hifens": hyphens >= 2,
        "reais_punycode": puny,
        "reais_3_ou_mais_rotulos": np.asarray([d.count(".") >= 2 for d in names]),
    }


def subsets(table: dict[str, np.ndarray], top_domains: set[str]) -> dict[str, np.ndarray]:
    """Máscaras dos conjuntos relatados (normais: FPR; suspeitas: recall)."""
    labels, profiles = table["labels"], table["profiles"]
    real = profiles == "normal_tranco"
    graft = profiles == "enxerto"
    masks = {
        "normais_laboratorio": (labels == 0) & ~real,
        "normais_tranco": (labels == 0) & real,
        "suspeitas_laboratorio": (labels == 1) & ~graft,
        "suspeitas_enxertadas": (labels == 1) & graft,
        "normais_todos": labels == 0,
        "suspeitas_todas": labels == 1,
    }
    if top_domains:
        masks["normais_tranco_top1000"] = real & np.isin(table["domains"], list(top_domains))
    return {name: mask for name, mask in masks.items() if mask.any()}


def bootstrap_ci(
    labels: np.ndarray, scores: np.ndarray, metric, rng: np.random.Generator,
    reps: int = BOOTSTRAP,
) -> tuple[float, float]:
    """IC de 95% por percentis, reamostrando domínios (cada domínio é uma unidade)."""
    values = []
    n = len(labels)
    for _ in range(reps):
        index = rng.integers(0, n, n)
        if labels[index].min() == labels[index].max():
            continue
        values.append(metric(labels[index], scores[index]))
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def pauc(labels: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    return float(roc_auc_score(labels, scores, max_fpr=max_fpr))


def system_rows(
    name: str, seed: str, validation: dict[str, np.ndarray], test: dict[str, np.ndarray],
    threshold: float, top_domains: set[str], rng: np.random.Generator,
    bootstrap: int = BOOTSTRAP,
) -> list[dict[str, object]]:
    """Linhas longas (sistema, seed, métrica, conjunto, valor, IC) de um checkpoint."""
    out: list[dict[str, object]] = []

    def add(metric: str, subset: str, value: float, low: float = math.nan,
            high: float = math.nan, count: int | None = None, total: int | None = None) -> None:
        out.append({"system": name, "seed": seed, "metric": metric, "subset": subset,
                    "value": value, "ci_low": low, "ci_high": high,
                    "count": count, "total": total, "threshold": threshold})

    flagged = test["scores"] > threshold
    for subset, mask in subsets(test, top_domains).items():
        k, n = int(flagged[mask].sum()), int(mask.sum())
        metric = "fpr" if subset.startswith("normais") else "recall"
        add(metric, subset, k / n, *wilson(k, n), count=k, total=n)

    # Recall por família, separado entre a zona do laboratório e o enxerto.
    graft = test["profiles"] == "enxerto"
    suspicious = test["labels"] == 1
    for family in sorted(set(test["families"][suspicious])):
        for prefix, place in (("familia", suspicious & ~graft), ("enxerto", suspicious & graft)):
            mask = place & (test["families"] == family)
            if mask.any():
                k, n = int(flagged[mask].sum()), int(mask.sum())
                add("recall", f"{prefix}_{family}", k / n, *wilson(k, n), count=k, total=n)

    # FPR nos nomes reais por forma do nome.
    real = (test["labels"] == 0) & (test["profiles"] == "normal_tranco")
    if real.any():
        for subset, stratum in real_name_strata(test["domains"]).items():
            mask = real & stratum
            if mask.any():
                k, n = int(flagged[mask].sum()), int(mask.sum())
                add("fpr", subset, k / n, *wilson(k, n), count=k, total=n)

    # Recall com o corte calibrado para um FPR alvo nos nomes reais da validação.
    real_validation = validation["scores"][
        (validation["labels"] == 0) & (validation["profiles"] == "normal_tranco")]
    if real_validation.size and real.any():
        for target in REAL_FPRS:
            cut = float(np.quantile(real_validation, 1 - target))
            hits = test["scores"] > cut
            k, n = int(hits[real].sum()), int(real.sum())
            add(f"fpr_real_realizado_{target:g}", "normais_tranco", k / n, *wilson(k, n),
                count=k, total=n)
            for subset, mask in (("suspeitas_laboratorio", suspicious & ~graft),
                                 ("suspeitas_enxertadas", suspicious & graft)):
                if mask.any():
                    k, n = int(hits[mask].sum()), int(mask.sum())
                    add(f"recall_a_fpr_real_{target:g}", subset, k / n, *wilson(k, n),
                        count=k, total=n)

    labels, scores = test["labels"], test["scores"]
    for metric, function in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score),
                             ("pauc_1pct", pauc)):
        add(metric, "teste", float(function(labels, scores)),
            *bootstrap_ci(labels, scores, function, rng, bootstrap))
    real = test["profiles"] == "normal_tranco"
    graft = test["profiles"] == "enxerto"
    if real.any() and graft.any():
        keep = real | graft
        add("roc_auc", "tranco_x_enxertos", float(roc_auc_score(labels[keep], scores[keep])),
            *bootstrap_ci(labels[keep], scores[keep], roc_auc_score, rng, bootstrap))

    normals_validation = validation["scores"][validation["labels"] == 0]
    for target in FIXED_FPRS:
        cut = float(np.quantile(normals_validation, 1 - target))
        hits = scores > cut
        k = int(hits[labels == 1].sum())
        n = int((labels == 1).sum())
        add(f"recall_a_fpr_{target:g}", "teste", k / n, *wilson(k, n), count=k, total=n)
        add(f"fpr_realizado_a_fpr_{target:g}", "teste", float(hits[labels == 0].mean()))

    fpr = float(flagged[labels == 0].mean())
    recall = float(flagged[labels == 1].mean())
    for prevalence in PREVALENCES:
        true_alerts = 10_000 * prevalence * recall
        false_alerts = 10_000 * (1 - prevalence) * fpr
        add(f"alertas_por_10k_p{prevalence:g}", "teste", true_alerts + false_alerts)
        add(f"alertas_falsos_por_10k_p{prevalence:g}", "teste", false_alerts)
        add(f"precisao_esperada_p{prevalence:g}", "teste",
            true_alerts / (true_alerts + false_alerts) if true_alerts + false_alerts else 0.0)
    return out


def score_split(loaded: LoadedModel, rows: list[dict[str, str]]) -> dict[str, np.ndarray]:
    return domain_table(rows, np.asarray(loaded.score(rows), dtype=float))


def discover(models_dir: Path) -> list[tuple[str, str, Path]]:
    """(modo, seed, pasta) para cada ``<modo>-s<seed>`` com ``model.pt``."""
    found = []
    for directory in sorted(models_dir.iterdir()) if models_dir.is_dir() else []:
        match = MODEL_DIR.match(directory.name)
        if match and (directory / "model.pt").is_file():
            found.append((match.group(1), match.group(2), directory))
    return found


def read_top_domains(ranking: Path | None, limit: int = TOP_RANK) -> set[str]:
    if ranking is None or not ranking.is_file():
        return set()
    top: set[str] = set()
    with ranking.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            if len(row) >= 2 and row[0].isdigit() and int(row[0]) <= limit:
                top.add(row[1].strip().lower())
    return top


def seed_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Média, desvio e extremos entre seeds para cada (sistema, métrica, conjunto)."""
    groups: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        if row["seed"] in {"v2", "base"}:
            continue
        key = (str(row["system"]), str(row["metric"]), str(row["subset"]))
        groups.setdefault(key, []).append(float(str(row["value"])))
    return [
        {"system": system, "metric": metric, "subset": subset, "seeds": len(values),
         "mean": float(np.mean(values)),
         "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
         "min": float(np.min(values)), "max": float(np.max(values))}
        for (system, metric, subset), values in sorted(groups.items())
    ]


def mcnemar_rows(decisions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
                 ) -> list[dict[str, object]]:
    """CharAE × HybridAE da mesma seed: acertos discordantes no mesmo teste."""
    rows = []
    for (mode, seed), (correct, _) in sorted(decisions.items()):
        if mode != "lexical" or ("hybrid", seed) not in decisions:
            continue
        other, _ = decisions[("hybrid", seed)]
        b = int((correct & ~other).sum())
        c = int((~correct & other).sum())
        rows.append({"seed": seed, "pairs": int(len(correct)), "only_charae_correct": b,
                     "only_hybrid_correct": c, "p_value": mcnemar_exact(b, c)})
    return rows


def famous_rows(name: str, seed: str, loaded: LoadedModel, threshold: float
                ) -> list[dict[str, object]]:
    rows = [{k: str(v) for k, v in extract_features(d).items()} for d in FAMOUS]
    scores = np.asarray(loaded.score(rows), dtype=float)
    return [{"system": name, "seed": seed, "domain": d, "score": float(s),
             "threshold": threshold, "verdict": "suspeita" if s > threshold else "normal"}
            for d, s in zip(FAMOUS, scores)]


def training_row(name: str, seed: str, directory: Path, loaded: LoadedModel
                 ) -> dict[str, object]:
    """Tamanho, épocas e parada de um checkpoint, para a tabela de treino do README."""
    history_path = directory / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    losses = [float(h["validation_loss"]) for h in history]
    best = int(history[int(np.argmin(losses))]["epoch"]) if losses else 0
    epochs = int(history[-1]["epoch"]) if history else 0
    patience = int(loaded.checkpoint.get("early_stop_patience", 0) or 0)
    return {
        "system": name, "seed": seed,
        "architecture": loaded.checkpoint.get("architecture", ""),
        "parameters": int(sum(p.numel() for p in loaded.model.parameters())),
        "epochs": epochs, "best_epoch": best,
        "early_stopping": bool(patience and epochs - best >= patience),
        "best_validation_loss": float(loaded.checkpoint.get("best_validation_loss", math.nan)),
        "threshold": float(loaded.checkpoint["threshold"]),
        "size_kib": round((directory / "model.pt").stat().st_size / 1024, 1),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(splits_dir: Path, models_dir: Path, baseline_dir: Path | None, output: Path,
        ranking: Path | None, bootstrap: int = BOOTSTRAP) -> dict[str, list]:
    validation_rows = read_rows(splits_dir / "validation.csv")
    test_rows = read_rows(splits_dir / "test.csv")
    top = read_top_domains(ranking)
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []
    famous: list[dict[str, object]] = []
    training: list[dict[str, object]] = []
    infra: list[dict[str, object]] = []
    decisions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    checkpoints = [(mode, seed, path) for mode, seed, path in discover(models_dir)]
    if baseline_dir is not None:
        checkpoints += [(mode, "v2", baseline_dir / f"autoencoder-{mode}")
                        for mode in ("lexical", "hybrid", "semantic")
                        if (baseline_dir / f"autoencoder-{mode}" / "model.pt").is_file()]
    if not checkpoints:
        raise SystemExit(f"Nenhum checkpoint <modo>-s<seed> em {models_dir}")
    # Baselines sem rede neural, calibrados como o source.train calibra os
    # autoencoders: P99 dos normais da validação, por registro.
    train_normals = [row for row in read_rows(splits_dir / "train.csv") if row["label"] == "normal"]
    forest = IsolationForestBaseline(SEED).fit(train_normals)
    normal_validation = [row for row in validation_rows if row["label"] == "normal"]
    for name, scorer in (("entropy", entropy_scores), ("isolation_forest", forest.score)):
        validation = domain_table(validation_rows, np.asarray(scorer(validation_rows), dtype=float))
        test = domain_table(test_rows, np.asarray(scorer(test_rows), dtype=float))
        threshold = percentile_threshold(np.asarray(scorer(normal_validation), dtype=float))
        rows += system_rows(name, "base", validation, test, threshold, top, rng, bootstrap)
    for mode, seed, path in checkpoints:
        loaded = load_checkpoint(path)
        validation = score_split(loaded, validation_rows)
        test = score_split(loaded, test_rows)
        # O limiar gravado no checkpoint: P99 dos normais da validação do próprio
        # dataset, por registro. É o mesmo que a demo estática usa, então o
        # veredito do relatório e o da página coincidem.
        threshold = float(loaded.checkpoint["threshold"])
        rows += system_rows(mode, seed, validation, test, threshold, top, rng, bootstrap)
        famous += famous_rows(mode, seed, loaded, threshold)
        infra += infra_rows(mode, seed, loaded, threshold)
        training.append(training_row(mode, seed, path, loaded))
        if seed != "v2":
            predicted = test["scores"] > threshold
            decisions[(mode, seed)] = (predicted == (test["labels"] == 1), test["domains"])
        print(f"{mode}-{seed}: limiar {threshold:.4f}")

    result = {"robustness": rows, "seeds": seed_summary(rows),
              "mcnemar": mcnemar_rows(decisions), "famous": famous,
              "training": training, "infra_check": infra}
    for name, table in result.items():
        if table:
            write_csv(output / f"{name}.csv", table)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/v3/splits"))
    parser.add_argument("--models-dir", type=Path, default=Path("results/v3"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("results"),
                        help="pasta com results/autoencoder-<modo> do v2 (antes × depois)")
    parser.add_argument("--ranking", type=Path, default=Path("data/external/tranco_top100k.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation-v3"))
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args()
    result = run(args.splits_dir, args.models_dir, args.baseline_dir, args.output,
                 args.ranking, args.bootstrap)
    keys = ("fpr", "recall")
    for row in result["robustness"]:
        if row["metric"] in keys:
            print(f"{row['system']:9s} {row['seed']:>3s} {row['metric']:6s} {row['subset']:24s} "
                  f"{row['value']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}] "
                  f"({row['count']}/{row['total']})")
    print(f"Salvo em {args.output}")


if __name__ == "__main__":
    main()

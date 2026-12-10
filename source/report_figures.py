"""Figuras do v3 com um estilo único: uma figura por pergunta, título que diz a conclusão.

Regras de estilo (valem para todas as figuras deste módulo):

* paleta Okabe-Ito, segura para daltonismo; cada sistema tem sempre a mesma cor
  e o v2 aparece na mesma cor, mais clara e tracejada;
* fonte de pelo menos 11 pt, para o projetor da sala;
* barras de taxa sempre com o intervalo de Wilson de 95% (``source.robustness``);
* nenhum número escrito à mão: tudo vem dos CSV de ``results/evaluation-v3`` ou
  é recalculado dos checkpoints sobre o teste do dataset-v3.

Uso: ``python -m source.report_figures`` depois de ``python -m source.robustness``.
"""

from __future__ import annotations

import argparse
import csv
import functools
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .features import extract_features  # noqa: E402
from .robustness import FAMOUS, domain_table, wilson  # noqa: E402
from .scoring import load_checkpoint, percentile_threshold, read_rows  # noqa: E402

OKABE_ITO = {"lexical": "#0072B2", "hybrid": "#E69F00", "semantic": "#009E73",
             "grey": "#999999", "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9"}
LABELS = {"lexical": "CharAE", "hybrid": "HybridAE", "semantic": "DenseAE"}
SUBSET_LABELS = {
    "normais_laboratorio": "normais do laboratório",
    "normais_tranco": "nomes reais nunca vistos",
    "normais_tranco_top1000": "top-1000 do Tranco",
    "suspeitas_laboratorio": "suspeitas do laboratório",
    "suspeitas_enxertadas": "suspeitas sob domínio real",
}
DEFAULT_SEED = "42"
EXAMPLES = ("google.com", "sigaa.ufrn.br", "6222f8b896.cdn.nuvem",
            "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com")

# Estilo das figuras do v3. Fica num dicionário e só vale dentro de cada função
# de figura (``styled``): um ``plt.rcParams.update`` no import vazava para
# qualquer figura feita depois no mesmo processo (as do v2 e os testes delas).
STYLE = {
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 11,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 160,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
}


def styled(function):
    """Aplica ``STYLE`` só durante a chamada, inclusive no ``savefig``."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return function(*args, **kwargs)
    return wrapper


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def ci_err(value: float, low: float, high: float) -> list[list[float]]:
    """Barras de erro assimétricas; o arredondamento não pode deixá-las negativas."""
    return [[max(value - low, 0.0)], [max(high - value, 0.0)]]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def metric(rows: list[dict[str, str]], system: str, seed: str, name: str, subset: str
           ) -> dict[str, str] | None:
    for row in rows:
        if (row["system"], row["seed"], row["metric"], row["subset"]) == (system, seed, name, subset):
            return row
    return None


# ------------------------------------------------------------------ 1. antes x depois
@styled
def before_after(rows: list[dict[str, str]], output: Path, seed: str = DEFAULT_SEED) -> Path:
    """FPR em nomes reais e recall nas suspeitas: v2 (só laboratório) × v3."""
    subsets = [("fpr", "normais_tranco_top1000"), ("fpr", "normais_tranco"),
               ("fpr", "normais_laboratorio"), ("recall", "suspeitas_laboratorio"),
               ("recall", "suspeitas_enxertadas")]
    subsets = [s for s in subsets if any(r["subset"] == s[1] for r in rows)]
    systems = [m for m in ("lexical", "hybrid", "semantic")
               if metric(rows, m, seed, "fpr", "normais_tranco")]
    figure, axes = plt.subplots(1, len(subsets), figsize=(3.3 * len(subsets), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.38
    for ax, (name, subset) in zip(axes, subsets):
        for i, system in enumerate(systems):
            for j, (tag, alpha, hatch) in enumerate((("v2", 0.35, "//"), (seed, 1.0, None))):
                row = metric(rows, system, tag, name, subset)
                if row is None:
                    continue
                value, low, high = (float(row[k]) for k in ("value", "ci_low", "ci_high"))
                x = i + (j - 0.5) * width
                ax.bar(x, value, width, color=OKABE_ITO[system], alpha=alpha, hatch=hatch,
                       edgecolor=OKABE_ITO[system], label=f"{LABELS[system]} {'v2' if tag == 'v2' else 'v3'}")
                ax.errorbar(x, value, yerr=ci_err(value, low, high), color="black",
                            capsize=3, lw=1)
        ax.set_xticks(range(len(systems)), [LABELS[s] for s in systems])
        ax.set_title(("FPR\n" if name == "fpr" else "Recall\n") + SUBSET_LABELS[subset],
                     fontsize=12)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("fração do conjunto (IC 95% de Wilson)")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(unique.values(), unique.keys(), loc="lower center", ncol=6, frameon=False,
                  bbox_to_anchor=(0.5, -0.06))
    lexical_v2 = metric(rows, "lexical", "v2", "fpr", "normais_tranco")
    lexical_v3 = metric(rows, "lexical", seed, "fpr", "normais_tranco")
    if lexical_v2 and lexical_v3:
        figure.suptitle(
            f"Com nomes reais no treino, o CharAE deixa de sinalizar "
            f"{pct(float(lexical_v2['value']))} e passa a sinalizar "
            f"{pct(float(lexical_v3['value']))} dos nomes reais nunca vistos",
            x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return save(figure, output / "before-after.png")


# ------------------------------------------------------------------ 2. curvas
class Scored:
    """Scores por domínio do teste (e normais da validação) de um checkpoint."""

    def __init__(self, path: Path, validation_rows, test_rows) -> None:
        self.loaded = load_checkpoint(path)
        self.validation = domain_table(validation_rows, self.loaded.score(validation_rows))
        self.test = domain_table(test_rows, self.loaded.score(test_rows))
        self.threshold = float(self.loaded.checkpoint["threshold"])
        self.families: dict[str, str] = {}

    def recalibrated(self) -> float:
        return percentile_threshold(self.validation["scores"][self.validation["labels"] == 0])


@styled
def roc_pr(scored: dict[tuple[str, str], Scored], output: Path) -> Path:
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5))
    for key, item in scored.items():
        system, tag = key
        labels, scores = item.test["labels"], item.test["scores"]
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        style = dict(color=OKABE_ITO[system], lw=2, ls="--" if tag == "v2" else "-",
                     alpha=0.6 if tag == "v2" else 1.0,
                     label=f"{LABELS[system]} {'v2' if tag == 'v2' else 'v3'}")
        left.plot(np.maximum(fpr, 1e-4), tpr, **style)
        right.plot(recall, precision, **style)
        flagged = scores > item.threshold
        point_fpr = max(float(flagged[labels == 0].mean()), 1e-4)
        point_tpr = float(flagged[labels == 1].mean())
        left.plot(point_fpr, point_tpr, "o", color=OKABE_ITO[system], ms=7,
                  mfc="white" if tag == "v2" else OKABE_ITO[system])
    left.set_xscale("log")
    left.set_xlim(1e-4, 1)
    left.set_xlabel("FPR (escala log)")
    left.set_ylabel("recall")
    left.set_title("ROC: o v3 alcança recall alto com FPR baixo")
    right.set_xlabel("recall")
    right.set_ylabel("precisão")
    right.set_title("Precisão × recall no teste do v3")
    left.legend(loc="lower right")
    figure.text(0.01, -0.02, "Círculos: ponto de operação no limiar P99 de cada modelo "
                "(vazio = limiar do v2). Teste do dataset-v3, por domínio único.",
                fontsize=10, color="#555555")
    figure.tight_layout()
    return save(figure, output / "roc-pr-v3.png")


@styled
def score_distributions(item: Scored, output: Path, name: str) -> Path:
    table = item.test
    groups = {
        "normais do laboratório": (table["labels"] == 0) & (table["profiles"] != "normal_tranco"),
        "nomes reais nunca vistos": table["profiles"] == "normal_tranco",
        "suspeitas do laboratório": (table["labels"] == 1) & (table["profiles"] != "enxerto"),
        "suspeitas sob domínio real": table["profiles"] == "enxerto",
    }
    colors = [OKABE_ITO["sky"], OKABE_ITO["semantic"], OKABE_ITO["red"], OKABE_ITO["purple"]]
    scores = table["scores"]
    low, high = np.percentile(scores, [0.5, 99.5])
    bins = np.linspace(low, high, 70)
    figure, ax = plt.subplots(figsize=(11, 4.6))
    for (label, mask), color in zip(groups.items(), colors):
        if mask.any():
            ax.hist(np.clip(scores[mask], low, high), bins=bins, density=True, alpha=0.55,
                    color=color, label=f"{label} ({int(mask.sum())})")
    ax.axvline(item.threshold, color="black", lw=2, ls="--")
    ax.text(item.threshold, ax.get_ylim()[1] * 0.95, "  limiar P99", va="top")
    ax.set_xlabel("score (erro de reconstrução padronizado)")
    ax.set_ylabel("densidade")
    ax.set_title("Os nomes reais ficam do lado normal do limiar; as suspeitas, do outro")
    ax.legend(loc="upper right")
    figure.tight_layout()
    return save(figure, output / f"score-distributions-{name}.png")


@styled
def operating_curve(item: Scored, output: Path, name: str) -> Path:
    """Recall e FPR em função do limiar, com o P99 marcado."""
    table = item.test
    scores = table["scores"]
    start, stop = np.percentile(scores, [1, 99.5])
    grid = np.linspace(float(start), float(stop), 300)
    sets = {
        "recall: suspeitas (todas)": (table["labels"] == 1, OKABE_ITO["red"], "-"),
        "FPR: nomes reais nunca vistos": (table["profiles"] == "normal_tranco", OKABE_ITO["semantic"], "-"),
        "FPR: normais do laboratório": ((table["labels"] == 0) & (table["profiles"] != "normal_tranco"),
                                        OKABE_ITO["sky"], "--"),
    }
    figure, ax = plt.subplots(figsize=(10, 4.6))
    for label, (mask, color, style) in sets.items():
        ax.plot(grid, [(scores[mask] > g).mean() for g in grid], color=color, ls=style, lw=2,
                label=label)
    ax.axvline(item.threshold, color="black", ls=":", lw=1.5)
    ax.text(item.threshold, 0.5, " P99 da validação", rotation=90, va="center")
    ax.set_xlabel("limiar")
    ax.set_ylabel("fração sinalizada")
    ax.set_title("Mover o limiar troca recall por falsos positivos; o P99 fica no joelho")
    ax.legend(loc="center right")
    figure.tight_layout()
    return save(figure, output / f"operating-curve-{name}.png")


# ------------------------------------------------------------------ 3. por família
@styled
def recall_by_family(item: Scored, output: Path, name: str) -> Path:
    table = item.test
    families: dict[str, dict[str, list[bool]]] = defaultdict(lambda: {"lab": [], "graft": []})
    test_rows_family = item.families
    flagged = table["scores"] > item.threshold
    for domain, label, profile, hit in zip(table["domains"], table["labels"], table["profiles"], flagged):
        if label != 1:
            continue
        kind = "graft" if profile == "enxerto" else "lab"
        families[test_rows_family[domain]][kind].append(bool(hit))
    names = sorted(families)
    figure, ax = plt.subplots(figsize=(11, 4.4))
    width = 0.4
    for j, (kind, color, label) in enumerate((("lab", OKABE_ITO["red"], "zona do laboratório"),
                                              ("graft", OKABE_ITO["purple"], "sob domínio real"))):
        for i, family in enumerate(names):
            hits = families[family][kind]
            if not hits:
                continue
            k, n = sum(hits), len(hits)
            low, high = wilson(k, n)
            x = i + (j - 0.5) * width
            ax.bar(x, k / n, width, color=color, label=label if i == 0 else None)
            ax.errorbar(x, k / n, yerr=ci_err(k / n, low, high), color="black", capsize=3, lw=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall (IC 95%)")
    overall = {f: sum(families[f]["lab"] + families[f]["graft"]) / max(len(families[f]["lab"] + families[f]["graft"]), 1)
               for f in names}
    worst = min(overall, key=overall.get) if overall else "—"
    ax.set_title(f"A família que mais escapa é {worst} (recall {pct(overall.get(worst, 0))})")
    ax.legend(loc="lower left")
    figure.tight_layout()
    return save(figure, output / f"recall-by-family-{name}.png")


# ------------------------------------------------------------------ 4. operação
@styled
def alerts(rows: list[dict[str, str]], output: Path, seed: str = DEFAULT_SEED) -> Path:
    systems = [s for s in ("lexical", "hybrid", "semantic") if metric(rows, s, seed, "fpr", "normais_tranco")]
    prevalences = ("0.001", "0.01")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, prevalence in zip(axes, prevalences):
        for i, system in enumerate(systems):
            for j, tag in enumerate(("v2", seed)):
                total = metric(rows, system, tag, f"alertas_por_10k_p{float(prevalence):g}", "teste")
                false = metric(rows, system, tag, f"alertas_falsos_por_10k_p{float(prevalence):g}", "teste")
                if total is None or false is None:
                    continue
                x = i + (j - 0.5) * 0.38
                t, f = float(total["value"]), float(false["value"])
                ax.bar(x, f, 0.38, color=OKABE_ITO["grey"], alpha=0.6 if tag == "v2" else 1)
                ax.bar(x, t - f, 0.38, bottom=f, color=OKABE_ITO[system], alpha=0.5 if tag == "v2" else 1)
                ax.text(x, t, f"{t:.0f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks([i + d for i in range(len(systems)) for d in (-0.19, 0.19)],
                      [f"{LABELS[s]}\n{'v2' if k == 0 else 'v3'}" for s in systems for k in range(2)],
                      fontsize=10)
        ax.set_title(f"{float(prevalence) * 100:g}% das consultas são túnel")
        ax.set_ylabel("alertas por 10 mil consultas")
    figure.suptitle("Cinza = alertas falsos. Com ataques raros, quase todo alerta do v2 é falso",
                    x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return save(figure, output / "alerts-per-10k.png")


# ------------------------------------------------------------------ 5. seeds
@styled
def seeds(rows: list[dict[str, str]], output: Path) -> Path:
    wanted = [("fpr", "normais_tranco"), ("fpr", "normais_laboratorio"),
              ("recall", "suspeitas_laboratorio"), ("recall", "suspeitas_enxertadas"),
              ("roc_auc", "teste")]
    systems = [s for s in ("lexical", "hybrid", "semantic")]
    figure, axes = plt.subplots(1, len(wanted), figsize=(3.1 * len(wanted), 4), sharey=False)
    for ax, (name, subset) in zip(axes, wanted):
        for i, system in enumerate(systems):
            values = [float(r["value"]) for r in rows if r["system"] == system and r["seed"] != "v2"
                      and r["metric"] == name and r["subset"] == subset]
            if not values:
                continue
            ax.scatter([i] * len(values), values, color=OKABE_ITO[system], s=40, zorder=3)
            ax.errorbar(i + 0.15, np.mean(values), yerr=np.std(values, ddof=1) if len(values) > 1 else 0,
                        fmt="_", color="black", ms=14, capsize=4)
        ax.set_xticks(range(len(systems)), [LABELS[s] for s in systems], fontsize=10)
        ax.set_title(f"{name.upper() if name != 'roc_auc' else 'ROC-AUC'}\n{SUBSET_LABELS.get(subset, subset)}",
                     fontsize=11)
    figure.suptitle("Cada ponto é uma seed; o traço é a média ± desvio", x=0.01, ha="left",
                    fontweight="bold")
    figure.tight_layout()
    return save(figure, output / "seeds.png")


# ------------------------------------------------------------------ 6. famosos
@styled
def famous(rows: list[dict[str, str]], output: Path, seed: str = DEFAULT_SEED) -> Path:
    data = {(r["system"], r["seed"], r["domain"]): (float(r["score"]), float(r["threshold"]))
            for r in rows if r["system"] == "lexical"}
    domains = [d for d in FAMOUS if ("lexical", seed, d) in data and ("lexical", "v2", d) in data]
    figure, ax = plt.subplots(figsize=(10, 0.36 * len(domains) + 1.6))
    for i, domain in enumerate(domains):
        old, old_t = data[("lexical", "v2", domain)]
        new, new_t = data[("lexical", seed, domain)]
        old_n, new_n = old - old_t, new - new_t  # distância ao próprio limiar
        ax.plot([old_n, new_n], [i, i], color="#bbbbbb", lw=2, zorder=1)
        ax.scatter(old_n, i, color=OKABE_ITO["lexical"], alpha=0.4, s=50, zorder=2,
                   label="CharAE v2" if i == 0 else None)
        ax.scatter(new_n, i, color=OKABE_ITO["lexical"], s=50, zorder=3,
                   label="CharAE v3" if i == 0 else None)
    ax.axvline(0, color="black", ls="--", lw=1.5)
    ax.text(0.2, len(domains) - 0.5, "suspeita →", va="center")
    ax.set_yticks(range(len(domains)), domains, fontfamily="monospace", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("score − limiar do próprio modelo (à direita do zero = sinalizado)")
    accepted = sum(1 for d in domains if data[("lexical", seed, d)][0] <= data[("lexical", seed, d)][1])
    ax.set_title(f"Domínios famosos: o v3 aceita {accepted} de {len(domains)}")
    ax.legend(loc="lower right")
    figure.tight_layout()
    return save(figure, output / "famous-domains.png")


# ------------------------------------------------------------------ 6b. infraestrutura
@styled
def infra(rows: list[dict[str, str]], output: Path, seed: str = DEFAULT_SEED) -> Path:
    """Score menos limiar de cada formato de infraestrutura (CharAE v3), do ``infra_check.csv``."""
    items = sorted(((float(r["score"]) - float(r["threshold"]), r["domain"]) for r in rows
                    if r["system"] == "lexical" and r["seed"] == seed))
    figure, ax = plt.subplots(figsize=(10, 0.3 * len(items) + 1.6))
    for i, (gap, _) in enumerate(items):
        flagged = gap > 0
        ax.barh(i, gap, color=OKABE_ITO["lexical"] if flagged else "#bbbbbb", height=0.7)
    ax.axvline(0, color="black", ls="--", lw=1.5)
    ax.set_yticks(range(len(items)), [d for _, d in items], fontfamily="monospace", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("score − limiar (à direita do zero = sinalizado)")
    flagged = sum(1 for gap, _ in items if gap > 0)
    ax.set_title(f"Formatos de infraestrutura: o CharAE sinaliza {flagged} de {len(items)}")
    figure.tight_layout()
    return save(figure, output / "infra-check.png")


# ------------------------------------------------------------------ 6c. forma do nome
@styled
def strata(rows: list[dict[str, str]], output: Path, seed: str = DEFAULT_SEED) -> Path:
    """FPR nos nomes reais por forma do nome (comprimento, dígitos, hífen...), com IC de Wilson."""
    from .readme_blocks import STRATA
    order = (("normais_tranco", "todos os nomes reais"),) + tuple(STRATA)
    systems = ("lexical", "hybrid", "semantic")
    data = {(r["system"], r["subset"]): r for r in rows
            if r["metric"] == "fpr" and r["seed"] == seed and r["system"] in systems}
    figure, ax = plt.subplots(figsize=(10, 0.62 * len(order) + 1.8))
    height = 0.26
    for j, system in enumerate(systems):
        for i, (subset, _) in enumerate(order):
            row = data.get((system, subset))
            if row is None:
                continue
            value, low, high = (float(row[k]) for k in ("value", "ci_low", "ci_high"))
            y = i + (j - 1) * height
            ax.barh(y, value, height=height * 0.9, color=OKABE_ITO[system],
                    label=LABELS[system] if i == 0 else None)
            ax.plot([low, high], [y, y], color="black", lw=1)
    ax.set_yticks(range(len(order)), [label.replace("`", "") for _, label in order])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("FPR nos nomes reais do teste (barra preta = IC de Wilson 95%)")
    ax.set_title("FPR por forma do nome: nomes longos e punycode concentram o erro")
    ax.legend(loc="lower right")
    figure.tight_layout()
    return save(figure, output / "real-name-strata.png")


# ------------------------------------------------------------------ 7. caracteres
@styled
def character_errors(scored: dict[tuple[str, str], Scored], output: Path) -> Path:
    import torch
    from .features import encode_domain
    from .scoring import text_error_matrix
    keys = [k for k in (("lexical", "v2"), ("lexical", DEFAULT_SEED)) if k in scored]
    figure, axes = plt.subplots(len(EXAMPLES), len(keys), figsize=(6.2 * len(keys), 1.15 * len(EXAMPLES) + 0.8))
    axes = np.atleast_2d(axes).reshape(len(EXAMPLES), len(keys))
    for j, key in enumerate(keys):
        loaded = scored[key].loaded
        for i, domain in enumerate(EXAMPLES):
            tokens = torch.from_numpy(encode_domain(domain)[None, :])
            rows = [{k: str(v) for k, v in extract_features(domain).items()}]
            with torch.no_grad():
                logits, _ = loaded.model(tokens, torch.zeros((1, 42)), mode="lexical")
            errors = text_error_matrix(logits, tokens)[0].numpy()[: len(domain)]
            score = float(loaded.score(rows)[0])
            ax = axes[i, j]
            ax.imshow(errors[None, :], aspect="auto", cmap="Reds", vmin=0, vmax=6)
            ax.set_yticks([])
            ax.set_xticks(range(len(domain)), list(domain), fontfamily="monospace", fontsize=9)
            verdict = "suspeita" if score > scored[key].threshold else "normal"
            ax.set_title(f"{'v2' if key[1] == 'v2' else 'v3'} · {domain} · score {score:.1f} · {verdict}",
                         fontsize=10, fontweight="normal")
    figure.suptitle("Onde está o erro: o v2 estranha o nome inteiro; o v3 só o trecho aleatório",
                    x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return save(figure, output / "character-errors.png")


# ------------------------------------------------------------------ 8. treino
@styled
def training_curves(models_dir: Path, output: Path) -> Path:
    import json
    modes = [m for m in ("lexical", "hybrid", "semantic") if any(models_dir.glob(f"{m}-s*/history.json"))]
    figure, axes = plt.subplots(1, max(len(modes), 1), figsize=(6 * max(len(modes), 1), 4.2), squeeze=False)
    for ax, mode in zip(axes[0], modes):
        for path in sorted(models_dir.glob(f"{mode}-s*/history.json")):
            history = json.loads(path.read_text(encoding="utf-8"))
            epochs = [h["epoch"] for h in history]
            ax.plot(epochs, [h["train_loss"] for h in history], color=OKABE_ITO[mode], alpha=0.35, lw=1)
            ax.plot(epochs, [h["validation_loss"] for h in history], color=OKABE_ITO[mode], lw=1.6,
                    label=f"validação, seed {path.parent.name.split('-s')[-1]}")
            best = min(history, key=lambda h: h["validation_loss"])
            ax.axvline(best["epoch"], color=OKABE_ITO[mode], ls=":", lw=1)
        ax.set_title(f"{LABELS[mode]} v3: a validação piora depois do melhor ponto", fontsize=12)
        ax.set_xlabel("época")
        ax.set_ylabel("perda (claro = treino)")
        ax.legend(fontsize=9)
    figure.tight_layout()
    return save(figure, output / "training-v3.png")


def run(splits_dir: Path, models_dir: Path, baseline_dir: Path, evaluation: Path,
        output: Path) -> list[Path]:
    rows = read_csv(evaluation / "robustness.csv")
    written = [before_after(rows, output), alerts(rows, output), famous(read_csv(evaluation / "famous.csv"), output)]
    if (evaluation / "infra_check.csv").is_file():
        written.append(infra(read_csv(evaluation / "infra_check.csv"), output))
    written.append(strata(rows, output))
    if any(r["seed"] not in {"v2", "base", DEFAULT_SEED} for r in rows):
        written.append(seeds(rows, output))
    validation_rows = read_rows(splits_dir / "validation.csv")
    test_rows = read_rows(splits_dir / "test.csv")
    family_of = {row["query"]: row.get("family", "") for row in test_rows}
    scored: dict[tuple[str, str], Scored] = {}
    for mode in ("lexical", "hybrid", "semantic"):
        path = models_dir / f"{mode}-s{DEFAULT_SEED}"
        if (path / "model.pt").is_file():
            scored[(mode, DEFAULT_SEED)] = Scored(path, validation_rows, test_rows)
    old = baseline_dir / "autoencoder-lexical"
    if (old / "model.pt").is_file():
        scored[("lexical", "v2")] = Scored(old, validation_rows, test_rows)
    for item in scored.values():
        item.families = family_of
    written.append(roc_pr(scored, output))
    main_key = ("lexical", DEFAULT_SEED)
    if main_key in scored:
        written += [score_distributions(scored[main_key], output, "charae-v3"),
                    operating_curve(scored[main_key], output, "charae-v3"),
                    recall_by_family(scored[main_key], output, "charae-v3")]
    written.append(character_errors(scored, output))
    written.append(training_curves(models_dir, output))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/v3/splits"))
    parser.add_argument("--models-dir", type=Path, default=Path("results/v3"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("results"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation-v3"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation-v3"))
    args = parser.parse_args()
    for path in run(args.splits_dir, args.models_dir, args.baseline_dir, args.evaluation,
                    args.output):
        print(path)


if __name__ == "__main__":
    main()

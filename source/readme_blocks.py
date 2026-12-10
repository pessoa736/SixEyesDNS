"""Blocos gerados do README: tabela de resultados do v3 e galeria com todas as figuras.

Os números do README não são digitados: ficam entre marcadores
``<!-- gerado:NOME -->`` e ``<!-- /gerado:NOME -->`` e saem daqui, dos CSV de
``results/evaluation-v3`` (``python -m source.robustness``). ``python -m source.readme_blocks`` reescreve os blocos;
``--check`` falha se o README divergir (o teste ``tests/test_readme_blocks.py``
roda o mesmo conferidor).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from .figure_index import FIGURES, existing

SYSTEMS = (("entropy", "base", "Entropia"), ("isolation_forest", "base", "Isolation Forest"),
           ("semantic", "42", "DenseAE"), ("lexical", "42", "CharAE"),
           ("hybrid", "42", "HybridAE"))
COLUMNS = (("fpr", "normais_tranco", "FPR nomes reais"),
           ("fpr", "normais_tranco_top1000", "FPR top-1000"),
           ("fpr", "normais_laboratorio", "FPR laboratório"),
           ("recall", "suspeitas_laboratorio", "Recall laboratório"),
           ("recall", "suspeitas_enxertadas", "Recall sob domínio real"),
           ("roc_auc", "teste", "ROC-AUC"),
           ("pauc_1pct", "teste", "pAUC até 1%"))
BLOCK = re.compile(r"(<!-- gerado:(?P<name>[\w-]+) -->\n)(?P<body>.*?)(<!-- /gerado:(?P=name) -->)", re.S)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def lookup(rows, system, seed, metric, subset):
    for row in rows:
        if (row["system"], row["seed"], row["metric"], row["subset"]) == (system, seed, metric, subset):
            return row
    return None


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def dec(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def results_table(evaluation: Path) -> str:
    """Teste do v3, por domínio único, limiar P99; IC de 95% entre colchetes."""
    rows = read(evaluation / "robustness.csv")
    seeds = {(r["system"], r["metric"], r["subset"]): r for r in read(evaluation / "seeds.csv")} \
        if (evaluation / "seeds.csv").is_file() else {}
    head = "| Sistema | " + " | ".join(c[2] for c in COLUMNS) + " |"
    lines = [head, "|---|" + "---:|" * len(COLUMNS)]
    for system, seed, label in SYSTEMS:
        cells = []
        for metric, subset, _ in COLUMNS:
            row = lookup(rows, system, seed, metric, subset)
            if row is None:
                cells.append("—")
                continue
            value = float(row["value"])
            if metric in {"fpr", "recall"}:
                cells.append(f"{pct(value)} [{pct(float(row['ci_low']))}; {pct(float(row['ci_high']))}]")
            else:
                cells.append(dec(value))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    spread = []
    for system, _, label in SYSTEMS:
        key = (system, "fpr", "normais_tranco")
        if key in seeds and int(seeds[key]["seeds"]) > 1:
            parts = []
            for metric, subset, name in (("fpr", "normais_tranco", "FPR nomes reais"),
                                         ("recall", "suspeitas_laboratorio", "recall laboratório"),
                                         ("recall", "suspeitas_enxertadas", "recall sob domínio real")):
                s = seeds.get((system, metric, subset))
                if s:
                    parts.append(f"{name} {pct(float(s['mean']))} ± {pct(float(s['std']))}")
            spread.append(f"- **{label}, {seeds[key]['seeds']} seeds:** " + "; ".join(parts) + ".")
    return "\n".join(lines) + ("\n\n" + "\n".join(spread) if spread else "") + "\n"


def before_after_table(evaluation: Path) -> str:
    rows = read(evaluation / "robustness.csv")
    lines = ["| Sistema | FPR nomes reais, v2 | FPR nomes reais, v3 | Recall laboratório, v2 | Recall laboratório, v3 |",
             "|---|---:|---:|---:|---:|"]
    for system, _, label in SYSTEMS[2:]:
        cells = []
        for metric, subset in (("fpr", "normais_tranco"), ("recall", "suspeitas_laboratorio")):
            for seed in ("v2", "42"):
                row = lookup(rows, system, seed, metric, subset)
                cells.append(pct(float(row["value"])) if row else "—")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    return "\n".join(lines) + "\n"


def headline(evaluation: Path) -> str:
    """Uma frase com o antes e o depois do CharAE, seed 42."""
    rows = read(evaluation / "robustness.csv")
    famous = read(evaluation / "famous.csv")

    def value(seed: str, metric: str, subset: str) -> str:
        row = lookup(rows, "lexical", seed, metric, subset)
        return pct(float(row["value"])) if row else "—"

    mine = [r for r in famous if r["system"] == "lexical" and r["seed"] == "42"]
    accepted = sum(r["verdict"] == "normal" for r in mine)
    return (
        "> Treinado só com o laboratório sintético, o CharAE sinalizava "
        f"**{value('v2', 'fpr', 'normais_tranco')}** dos nomes reais nunca vistos. "
        "Retreinado com nomes reais, sinaliza "
        f"**{value('42', 'fpr', 'normais_tranco')}**, aceita **{accepted} de {len(mine)}** "
        "domínios famosos e encontra "
        f"**{value('42', 'recall', 'suspeitas_laboratorio')}** dos túneis do laboratório e "
        f"**{value('42', 'recall', 'suspeitas_enxertadas')}** dos túneis sob domínios reais, "
        "no teste do dataset-v3 com a seed 42.\n"
    )


def dataset_table(summary: Path) -> str:
    """Contagens do dataset-v3 por split, de ``data/processed/v3/summary.json``."""
    data = json.loads(summary.read_text(encoding="utf-8"))
    names = {"train": "treino", "validation": "validação", "test": "teste"}
    lines = ["| Split | Registros | Domínios únicos | Nomes reais | Túneis do laboratório | Túneis sob domínio real |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, label in names.items():
        split = data["splits"][key]
        by = split["rows_by_label_profile"]
        lab = sum(v for k, v in by.items() if k.startswith("suspeita/") and k != "suspeita/enxerto")
        lines.append(f"| {label} | {split['rows']:,} | {split['unique_domains']:,} | {split['real_domains']:,} "
                     f"| {lab:,} | {split['grafted']:,} |".replace(",", "."))
    return "\n".join(lines) + "\n"


def gallery(root: Path) -> str:
    """Todas as figuras, por seção, em blocos recolhíveis."""
    out: list[str] = []
    section = None
    for figure in existing(root):
        if figure.section != section:
            if section is not None:
                out.append("\n</details>\n")
            section = figure.section
            out.append(f"<details>\n<summary><strong>{section}</strong></summary>\n")
        out.append(f"\n**{figure.caption}** · `{figure.path}`\n\n![{figure.caption}]({figure.path})\n")
    if section is not None:
        out.append("\n</details>\n")
    return "".join(out)


def blocks(root: Path, evaluation: Path) -> dict[str, str]:
    out = {"tabela-v3": results_table(evaluation), "antes-depois": before_after_table(evaluation),
           "destaque": headline(evaluation), "galeria": gallery(root)}
    summary = root / "data" / "processed" / "v3" / "summary.json"
    if summary.is_file():
        out["dados-v3"] = dataset_table(summary)
    return out


def render(readme: str, generated: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match["name"]
        body = generated.get(name, match["body"])
        return match.group(1) + body + match.group(4)
    return BLOCK.sub(replace, readme)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation-v3"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = args.readme.read_text(encoding="utf-8")
    new = render(text, blocks(Path("."), args.evaluation))
    if args.check:
        if new != text:
            raise SystemExit("README desatualizado: rode python -m source.readme_blocks")
        print("README confere com results/")
        return
    args.readme.write_text(new, encoding="utf-8")
    print(f"{args.readme}: blocos {', '.join(m['name'] for m in BLOCK.finditer(new))} atualizados")


if __name__ == "__main__":
    main()

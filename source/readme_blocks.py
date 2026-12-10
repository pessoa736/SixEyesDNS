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
SYSTEMS_BY_STRENGTH = (("lexical", "42", "CharAE"), ("hybrid", "42", "HybridAE"),
                       ("semantic", "42", "DenseAE"), ("entropy", "base", "Entropia"),
                       ("isolation_forest", "base", "Isolation Forest"))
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


LABELS = {"lexical": "CharAE", "hybrid": "HybridAE", "semantic": "DenseAE",
          "entropy": "Entropia", "isolation_forest": "Isolation Forest"}
FAMILIES = ("base32", "base64", "hex", "mixed", "low_entropy", "dictionary", "short")
STRATA = (("reais_ate_14_caracteres", "até 14 caracteres"),
          ("reais_15_a_19_caracteres", "15 a 19 caracteres"),
          ("reais_20_a_29_caracteres", "20 a 29 caracteres"),
          ("reais_30_ou_mais_caracteres", "30 caracteres ou mais"),
          ("reais_3_ou_mais_digitos", "3 dígitos ou mais"),
          ("reais_com_hifen", "hífen no primeiro rótulo"),
          ("reais_2_ou_mais_hifens", "2 hífens ou mais no primeiro rótulo"),
          ("reais_punycode", "punycode (`xn--`)"),
          ("reais_3_ou_mais_rotulos", "3 rótulos ou mais"))
REAL_TARGETS = ("0.001", "0.005", "0.01")


def pct2(x: float) -> str:
    return f"{100 * x:.2f}%".replace(".", ",")


def ci_cell(row: dict[str, str] | None) -> str:
    if row is None:
        return "—"
    return f"{pct(float(row['value']))} [{pct(float(row['ci_low']))}; {pct(float(row['ci_high']))}]"


def training_table(evaluation: Path) -> str:
    """Tamanho, épocas e parada de cada checkpoint do v3 (``training.csv``)."""
    rows = [r for r in read(evaluation / "training.csv") if r["seed"] != "v2"]
    order = {"lexical": 0, "hybrid": 1, "semantic": 2}
    rows.sort(key=lambda r: (order.get(r["system"], 9), int(r["seed"])))
    lines = ["| Sistema | Seed | Parâmetros | Épocas | Melhor época | Early stopping | Limiar P99 | Arquivo |",
             "|---|---:|---:|---:|---:|---|---:|---:|"]
    for r in rows:
        stopped = "sim" if r["early_stopping"] == "True" else "**não**"
        params = f"{int(r['parameters']):,}".replace(",", ".")
        threshold = f"{float(r['threshold']):.3f}".replace(".", ",")
        size = f"{float(r['size_kib']) / 1024:.1f}".replace(".", ",")
        lines.append(f"| {LABELS[r['system']]} | {r['seed']} | {params} | {r['epochs']} "
                     f"| {r['best_epoch']} | {stopped} | {threshold} | {size} MiB |")
    return "\n".join(lines) + "\n"


def family_table(evaluation: Path) -> str:
    """Recall por família na zona do laboratório e sob domínio real (seed 42 e baselines)."""
    rows = read(evaluation / "robustness.csv")
    head = "| Família | " + " | ".join(label for _, _, label in SYSTEMS_BY_STRENGTH) + " |"
    lines = [head, "|---|" + "---:|" * len(SYSTEMS_BY_STRENGTH)]
    for family in FAMILIES:
        cells = []
        for system, seed, _ in SYSTEMS_BY_STRENGTH:
            lab = lookup(rows, system, seed, "recall", f"familia_{family}")
            graft = lookup(rows, system, seed, "recall", f"enxerto_{family}")
            if lab is None and graft is None:
                cells.append("—")
                continue
            cells.append(" / ".join(pct(float(r["value"])) if r else "—" for r in (lab, graft)))
        lines.append(f"| `{family}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def real_fpr_table(evaluation: Path) -> str:
    """Recall com o corte calibrado para um FPR alvo nos nomes reais da validação."""
    rows = read(evaluation / "robustness.csv")
    head = "| Sistema | " + " | ".join(f"FPR alvo {pct(float(t)).replace(',0%', '%')}" for t in REAL_TARGETS) + " |"
    lines = [head, "|---|" + "---|" * len(REAL_TARGETS)]
    for system, seed, label in SYSTEMS_BY_STRENGTH:
        cells = []
        for target in REAL_TARGETS:
            lab = lookup(rows, system, seed, f"recall_a_fpr_real_{float(target):g}", "suspeitas_laboratorio")
            graft = lookup(rows, system, seed, f"recall_a_fpr_real_{float(target):g}", "suspeitas_enxertadas")
            real = lookup(rows, system, seed, f"fpr_real_realizado_{float(target):g}", "normais_tranco")
            if lab is None:
                cells.append("—")
                continue
            cells.append(f"{pct(float(lab['value']))} / {pct(float(graft['value'])) if graft else '—'}"
                         f" · FPR {pct2(float(real['value'])) if real else '—'}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def strata_table(evaluation: Path) -> str:
    """FPR nos nomes reais do teste por forma do nome (seed 42 e entropia)."""
    rows = read(evaluation / "robustness.csv")
    systems = (("lexical", "42", "CharAE"), ("hybrid", "42", "HybridAE"), ("entropy", "base", "Entropia"))
    lines = ["| Nomes reais do teste | Nomes | " + " | ".join(s[2] for s in systems) + " |",
             "|---|---:|" + "---:|" * len(systems)]
    strata = (("normais_tranco", "todos"),) + STRATA
    for subset, label in strata:
        first = lookup(rows, "lexical", "42", "fpr", subset)
        if first is None:
            continue
        cells = [ci_cell(lookup(rows, s, seed, "fpr", subset)) for s, seed, _ in systems]
        lines.append(f"| {label} | {int(first['total']):,} | ".replace(",", ".") + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def infra_table(evaluation: Path) -> str:
    """Nomes no formato de infraestrutura real: score do CharAE seed 42 e quantas seeds sinalizam."""
    rows = [r for r in read(evaluation / "infra_check.csv") if r["system"] == "lexical" and r["seed"] != "v2"]
    seeds = sorted({r["seed"] for r in rows}, key=int)
    lines = ["| Categoria | Nome | Formato | Score, seed 42 | Seeds que sinalizam |",
             "|---|---|---|---:|---:|"]
    by_domain: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_domain.setdefault(r["domain"], []).append(r)
    flagged_42 = 0
    for domain, group in by_domain.items():
        main = next((r for r in group if r["seed"] == "42"), group[0])
        hits = sum(r["verdict"] == "suspeita" for r in group)
        flagged_42 += main["verdict"] == "suspeita"
        score = f"{float(main['score']):.2f}".replace(".", ",")
        mark = f"**{score}**" if main["verdict"] == "suspeita" else score
        lines.append(f"| {main['category']} | `{domain}` | {main['kind']} | {mark} | {hits} de {len(group)} |")
    limiar = f"{float(rows[0]['threshold']):.3f}".replace(".", ",") if rows else "—"
    return ("\n".join(lines) + f"\n\nEm negrito, acima do limiar P99 da seed 42 ({limiar}): "
            f"**{flagged_42} de {len(by_domain)}** nomes; seeds avaliadas: {', '.join(seeds)}.\n")


def comparison(evaluation: Path) -> str:
    """CharAE × HybridAE na média das seeds, com McNemar pareado, sem eleger vencedor."""
    seeds = {(r["system"], r["metric"], r["subset"]): r for r in read(evaluation / "seeds.csv")}
    keys = (("recall", "suspeitas_laboratorio"), ("recall", "suspeitas_enxertadas"),
            ("fpr", "normais_tranco"))
    char = [seeds.get(("lexical", m, s)) for m, s in keys]
    hyb = [seeds.get(("hybrid", m, s)) for m, s in keys]
    if any(v is None for v in char + hyb):
        return ""

    def mean(row: dict[str, str]) -> float:
        return float(row["mean"])

    def describe(label: str, values: list[dict[str, str]]) -> str:
        spread = [f"{pct(mean(v))} ± {pct(float(v['std']))}" for v in values]
        return (f"o {label} encontra {spread[0]} dos túneis do laboratório e {spread[1]} dos "
                f"túneis sob domínio real e sinaliza {spread[2]} dos nomes reais")

    n = min(int(char[0]["seeds"]), int(hyb[0]["seeds"]))
    text = f"Na média de {n} seeds, {describe('CharAE', char)}; {describe('HybridAE', hyb)}. "
    c_recall, h_recall = mean(char[0]), mean(hyb[0])
    c_fpr, h_fpr = mean(char[2]), mean(hyb[2])
    # Diferença de FPR menor que o desvio entre seeds não é troca: é a mesma faixa.
    noise = max(float(char[2]["std"]), float(hyb[2]["std"]))
    if abs(c_fpr - h_fpr) <= noise:
        leader = "CharAE" if c_recall >= h_recall else "HybridAE"
        text += ("Os falsos positivos em nomes reais ficam na mesma faixa, dentro da variação "
                 f"entre seeds; o {leader} encontra mais túneis.")
    elif c_recall >= h_recall and c_fpr > h_fpr:
        text += "Há uma troca, não um vencedor: o CharAE encontra mais túneis e o HybridAE erra menos em nomes reais."
    elif h_recall >= c_recall and h_fpr > c_fpr:
        text += "Há uma troca, não um vencedor: o HybridAE encontra mais túneis e o CharAE erra menos em nomes reais."
    else:
        leader = "CharAE" if c_recall >= h_recall else "HybridAE"
        text += f"Na média, o {leader} tem mais recall sem ter mais falsos positivos em nomes reais."
    path = evaluation / "mcnemar.csv"
    if path.is_file():
        pairs = sorted(read(path), key=lambda r: int(r["seed"]))
        if pairs:
            values = "; ".join(f"seed {r['seed']}, p = {float(r['p_value']):.3g}".replace(".", ",")
                               for r in pairs)
            text += (" No teste de McNemar pareado, que compara os acertos dos dois no mesmo "
                     f"teste: {values}.")
    return text + "\n"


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
    if (evaluation / "seeds.csv").is_file():
        sentence = comparison(evaluation)
        if sentence:
            out["comparacao"] = sentence
    if (evaluation / "training.csv").is_file():
        out["treino-v3"] = training_table(evaluation)
    if (evaluation / "infra_check.csv").is_file():
        out["infra"] = infra_table(evaluation)
    rows = read(evaluation / "robustness.csv")
    if any(r["subset"].startswith("familia_") for r in rows):
        out["familias"] = family_table(evaluation)
    if any(r["metric"].startswith("recall_a_fpr_real_") for r in rows):
        out["baselines-reais"] = real_fpr_table(evaluation)
    if any(r["subset"].startswith("reais_") for r in rows):
        out["estratos"] = strata_table(evaluation)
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

"""Gera ``doc/apresentacao.pdf``: 8 slides para até 10 minutos e um apêndice com todas as figuras.

Os números dos slides são lidos de ``results/`` na hora de gerar (nada digitado à
mão), e o apêndice percorre ``source.figure_index.FIGURES``, a mesma lista que o
teste usa para exigir cada figura no README. Uso: ``python -m source.slides``.
"""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .figure_index import FIGURES, existing  # noqa: E402

WIDTH, HEIGHT = 13.333, 7.5
INK, MUTED, ACCENT, BAD, GOOD = "#1d1d1f", "#5f6368", "#4b3fb0", "#c0392b", "#1e7f5c"
FOOTER = "SixEyesDNS · Aprendizado Profundo 2026.2 · Davi dos Santos Passos"
DEMO_URL = "pessoa736.github.io/SixEyesDNS"
REPO_URL = "github.com/pessoa736/SixEyesDNS"
# Quem fez o quê, para o slide de créditos (mesmo conteúdo da seção "Uso de IA" do README).
AI_USE = (
    ("Uso de IA · início do projeto",
     "GLM 5.3 Flash e Kimi K3.1 Pro, via NVIDIA NIM · Kimi K3, ChatGPT Terra 6 e ChatGPT Sol 6, via GitHub Copilot",
     "código inicial · estrutura de pastas · laboratório Docker · scripts do dataset · treino dos modelos"),
    ("Uso de IA · resto do projeto",
     "Claude Opus 5.5 xhigh, da Anthropic",
     "melhorias no que já existia · página estática · PDF e apresentação interativa"),
)
LABELS = {"lexical": "CharAE", "hybrid": "HybridAE", "semantic": "DenseAE",
          "entropy": "Entropia", "isolation_forest": "Isolation Forest"}


# ------------------------------------------------------------------ dados
class Numbers:
    """Lê os CSV do relatório e formata números no padrão brasileiro."""

    def __init__(self, evaluation: Path, summary: Path) -> None:
        with (evaluation / "robustness.csv").open(newline="", encoding="utf-8") as file:
            self.rows = list(csv.DictReader(file))
        seeds = evaluation / "seeds.csv"
        self.seeds = list(csv.DictReader(seeds.open(newline="", encoding="utf-8"))) if seeds.is_file() else []
        self.summary = json.loads(summary.read_text(encoding="utf-8"))

    def value(self, system: str, seed: str, metric: str, subset: str) -> float:
        for row in self.rows:
            if (row["system"], row["seed"], row["metric"], row["subset"]) == (system, seed, metric, subset):
                return float(row["value"])
        raise KeyError((system, seed, metric, subset))

    def spread(self, system: str, metric: str, subset: str) -> tuple[float, float, int] | None:
        for row in self.seeds:
            if (row["system"], row["metric"], row["subset"]) == (system, metric, subset):
                return float(row["mean"]), float(row["std"]), int(row["seeds"])
        return None

    @staticmethod
    def pct(x: float, digits: int = 1) -> str:
        return f"{100 * x:.{digits}f}%".replace(".", ",")

    @staticmethod
    def num(x: float, digits: int = 3) -> str:
        return f"{x:.{digits}f}".replace(".", ",")


# ------------------------------------------------------------------ desenho
def slide(pdf: PdfPages, number: list[int], section: str, title: str):
    figure = plt.figure(figsize=(WIDTH, HEIGHT))
    figure.patch.set_facecolor("white")
    if section:
        figure.text(0.045, 0.925, section.upper(), color=ACCENT, fontsize=12, fontweight="bold")
    figure.text(0.045, 0.865, title, color=INK, fontsize=26, fontweight="bold", va="center")
    number[0] += 1
    figure.text(0.045, 0.03, FOOTER, color=MUTED, fontsize=10)
    figure.text(0.955, 0.03, str(number[0]), color=MUTED, fontsize=10, ha="right")
    return figure


def bullets(figure, items: list[str], x: float = 0.05, y: float = 0.76, width: int = 58,
            size: int = 17, gap: float = 0.018) -> float:
    for item in items:
        sub = item.startswith("  ")
        text = textwrap.fill(item.strip(), width=width - (4 if sub else 0))
        lines = text.count("\n") + 1
        figure.text(x + (0.025 if sub else 0), y, ("– " if sub else "• ") + text.replace("\n", "\n   "),
                    fontsize=size - (2 if sub else 0), color=INK if not sub else MUTED, va="top",
                    linespacing=1.3)
        y -= lines * (size * 1.3 / 72 / HEIGHT) + gap
    return y


def image(figure, path: Path, rect: tuple[float, float, float, float]) -> None:
    axis = figure.add_axes(rect)
    axis.axis("off")
    if not path.is_file():  # figura ainda não gerada: deixa o aviso no lugar
        axis.text(0.5, 0.5, f"figura ausente:\n{path}", ha="center", va="center", color=BAD)
        return
    axis.imshow(mpimg.imread(path))


def finish(pdf: PdfPages, figure) -> None:
    pdf.savefig(figure)
    plt.close(figure)


# ------------------------------------------------------------------ slides
def build(output: Path, evaluation: Path, summary: Path, root: Path) -> int:
    n = Numbers(evaluation, summary)
    seed = "42"
    figure_path = {f.path: root / f.path for f in FIGURES}
    count = [0]
    real_v2 = n.value("lexical", "v2", "fpr", "normais_tranco")
    real_v3 = n.value("lexical", seed, "fpr", "normais_tranco")
    with PdfPages(output) as pdf:
        # 1. título
        figure = plt.figure(figsize=(WIDTH, HEIGHT))
        count[0] += 1
        figure.text(0.06, 0.66, "SixEyesDNS", fontsize=54, fontweight="bold", color=INK)
        figure.text(0.06, 0.55, "Detecção de anomalias em consultas DNS com autoencoders\n"
                    "para identificação de tunelamento e exfiltração de dados",
                    fontsize=22, color=INK, va="top", linespacing=1.35)
        figure.text(0.06, 0.30, "Davi dos Santos Passos", fontsize=18, color=INK)
        figure.text(0.06, 0.25, "Aprendizado Profundo 2026.2 · Unidade III · "
                    "Autoencoders para Anomalias e Ruído", fontsize=14, color=MUTED)
        figure.text(0.06, 0.13, f"demo: {DEMO_URL}      código: {REPO_URL}", fontsize=14, color=ACCENT)
        finish(pdf, figure)

        # 2. problema
        figure = slide(pdf, count, "1 · Introdução", "O problema: dados escondidos no DNS")
        bullets(figure, [
            "Quase toda rede deixa o DNS passar pelo firewall: é um canal discreto.",
            "No tunelamento, os dados viajam codificados nos subdomínios, "
            "em base32, hex ou base64.",
            "Ataques rotulados são raros: um classificador supervisionado não é realista.",
            "Proposta: aprender só o que é normal e medir o quanto cada nome foge disso.",
        ], width=60)
        figure.text(0.05, 0.27, "normal", fontsize=14, color=GOOD, fontweight="bold")
        figure.text(0.05, 0.22, "canary.mail.cobalto.test   ·   sigaa.ufrn.br", fontsize=18,
                    family="monospace", color=INK)
        figure.text(0.05, 0.15, "túnel", fontsize=14, color=BAD, fontweight="bold")
        figure.text(0.05, 0.10, "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com", fontsize=18,
                    family="monospace", color=INK)
        finish(pdf, figure)

        # 3. dados
        splits = n.summary["splits"]
        reals = sum(s["real_domains"] for s in splits.values())
        figure = slide(pdf, count, "2 · Tecnologias e abordagens", "Dados: laboratório sintético e nomes reais")
        image(figure, figure_path["doc/figures/pipeline.png"], (0.40, 0.08, 0.58, 0.72))
        bullets(figure, [
            "Laboratório Docker: dnsmasq, BIND9, Unbound; 20.000 consultas, "
            "15% de túneis em 7 famílias.",
            f"Nomes reais: {reals:,} domínios do ranking Tranco".replace(",", ".") +
            ", divididos por marca.",
            "  o teste só tem marcas nunca vistas no treino",
            "Túneis também sob domínios reais (enxertos): o TLD não denuncia a classe.",
            "Treino só com normais; limiar = P99 dos normais da validação.",
        ], width=36, size=15, y=0.76)
        finish(pdf, figure)

        # 4. modelos
        figure = slide(pdf, count, "2 · Tecnologias e abordagens", "Modelos: três autoencoders e dois baselines")
        image(figure, figure_path["doc/figures/architectures.png"], (0.36, 0.08, 0.62, 0.74))
        bullets(figure, [
            "CharAE: 64 caracteres → 16 números → 64 caracteres.",
            "DenseAE: 42 atributos lexicais.",
            "HybridAE: os dois ramos juntos.",
            "Score: erro de reconstrução padronizado.",
            "PyTorch, Adam, máscara e ruído na entrada, early stopping, 3 seeds.",
            "Baselines: entropia de Shannon e Isolation Forest.",
        ], width=32, size=15)
        finish(pdf, figure)

        # 5. o achado
        figure = slide(pdf, count, "3 · Resultados", "O achado: o primeiro modelo recusava o mundo real")
        image(figure, figure_path["results/evaluation-v3/famous-domains.png"], (0.47, 0.07, 0.51, 0.76))
        bullets(figure, [
            f"Treinado só no laboratório, o CharAE sinalizava {n.pct(real_v2)} "
            "dos nomes reais, google.com incluído.",
            "Ele decorou o vocabulário fictício: detectava novidade, não aleatoriedade.",
            "Testei duas correções: mudar a arquitetura ou mudar os dados.",
            f"Mudar os dados resolveu: com nomes reais no treino, {n.pct(real_v3)} "
            "de falsos positivos em marcas nunca vistas.",
        ], width=40, size=15)
        finish(pdf, figure)

        # 6. resultados
        figure = slide(pdf, count, "3 · Resultados", "Resultados no teste do dataset-v3")
        columns = [("fpr", "normais_tranco", "FPR\nnomes reais"),
                   ("fpr", "normais_laboratorio", "FPR\nlaboratório"),
                   ("recall", "suspeitas_laboratorio", "Recall\nlaboratório"),
                   ("recall", "suspeitas_enxertadas", "Recall\nsob domínio real"),
                   ("roc_auc", "teste", "ROC-AUC")]
        systems = [("entropy", "base"), ("isolation_forest", "base"), ("semantic", seed),
                   ("lexical", seed), ("hybrid", seed)]
        table = []
        for system, tag in systems:
            cells = [LABELS[system]]
            for metric, subset, _ in columns:
                try:
                    value = n.value(system, tag, metric, subset)
                except KeyError:  # sistema ainda não avaliado
                    cells.append("—")
                    continue
                text = n.num(value) if metric == "roc_auc" else n.pct(value)
                spread = n.spread(system, metric, subset) if tag != "base" else None
                if spread and spread[2] > 1:
                    text += f"\n± {n.pct(spread[1]) if metric != 'roc_auc' else n.num(spread[1])}"
                cells.append(text)
            table.append(cells)
        axis = figure.add_axes((0.05, 0.25, 0.9, 0.55))
        axis.axis("off")
        drawn = axis.table(cellText=table, colLabels=["Sistema"] + [c[2] for c in columns],
                           loc="upper center", cellLoc="center")
        drawn.auto_set_font_size(False)
        drawn.set_fontsize(14)
        drawn.scale(1, 3.1)
        for (row, _), cell in drawn.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if row == 0:
                cell.set_text_props(fontweight="bold")
        spread = n.spread("lexical", "fpr", "normais_tranco")
        seeds_text = (f"Autoencoders: seed 42; ± = desvio entre {spread[2]} seeds."
                      if spread and spread[2] > 1 else "Autoencoders: uma seed.")
        figure.text(0.05, 0.16, "Por domínio único, limiar P99 da validação. " + seeds_text,
                    fontsize=12, color=MUTED)
        figure.text(0.05, 0.11, compare(n, seed), fontsize=14, color=INK)
        finish(pdf, figure)

        # 7. demo
        figure = slide(pdf, count, "4 · Demonstração prática", "Demonstração: tudo roda no navegador")
        bullets(figure, [
            "Página estática no GitHub Pages: os pesos vão para o navegador, "
            "nada sai da máquina.",
            "Testar domínio: v2 e v3 lado a lado, com o erro por caractere.",
            "Monitor ao vivo: um resolvedor simulado; quando uma zona junta "
            "5 nomes suspeitos em 60 s, o suporte recebe um aviso.",
            "Roteiro: google.com, um hash de CDN e um payload base32; depois o "
            "monitor com a exfiltração.",
        ], width=44, size=16)
        figure.text(0.05, 0.22, DEMO_URL, fontsize=28, color=ACCENT, fontweight="bold")
        if (root / "doc/figures/demo-web.png").is_file():
            image(figure, root / "doc/figures/demo-web.png", (0.55, 0.12, 0.43, 0.68))
        finish(pdf, figure)

        # 8. limites e conclusões
        figure = slide(pdf, count, "Fechamento", "Limites e conclusões")
        bullets(figure, [
            "Conclusões",
            "  o que define o normal são os dados: a mesma rede, com nomes reais, "
            "aceita domínios famosos",
            "  os autoencoders de caracteres superam entropia e Isolation Forest",
            "  limiar e prevalência pesam tanto quanto a arquitetura",
            "Limites",
            "  túneis curtos levam poucos bits por consulta e escapam",
            "  o modelo vê só o nome; tráfego do laboratório é sintético",
            infra_limit(Path(evaluation)),
            "  é um sinal para priorizar análise humana, não um bloqueador",
            "Próximo passo: agregar consultas por zona ao longo do tempo.",
        ], width=70, size=16, gap=0.012)
        finish(pdf, figure)

        # 9. créditos e referências
        figure = slide(pdf, count, "Fechamento", "Créditos e referências")
        figure.text(0.05, 0.775, "Autor: Davi dos Santos Passos · Aprendizado Profundo 2026.2, UFRN · "
                    + REPO_URL, fontsize=14, color=INK)
        refs = [
            "Vincent et al., Denoising Autoencoders, ICML 2008",
            "Liu, Ting e Zhou, Isolation Forest, ICDM 2008",
            "Le Pochat et al., Tranco, NDSS 2019 · lista JZW4Y",
            "Laine et al., NeurIPS 2019 · Krull et al., Noise2Void, CVPR 2019",
            "Kingma e Ba, Adam, ICLR 2015",
            "Wilson, JASA 1927 · McNemar, Psychometrika 1947",
            "PyTorch, scikit-learn, NumPy, Matplotlib, Gradio",
            "Dnsmasq, BIND9, Unbound e Kea no laboratório",
        ]
        for index, ref in enumerate(refs):
            column, row = divmod(index, 4)
            figure.text(0.05 + column * 0.46, 0.70 - row * 0.055, "• " + ref, fontsize=13, color=INK, va="top")
        for index, (label, models, role) in enumerate(AI_USE):
            left = 0.05 + index * 0.46
            box = figure.add_axes((left, 0.10, 0.43, 0.3))
            box.set_xticks([]); box.set_yticks([])
            box.set_facecolor("#f3f1fc")
            for spine in box.spines.values():
                spine.set_visible(False)
            box.text(0.04, 0.86, label.upper(), fontsize=11, color=MUTED, fontweight="bold", va="top")
            box.text(0.04, 0.70, textwrap.fill(models, 58), fontsize=12.5, color=INK, fontweight="bold",
                     va="top", linespacing=1.3)
            box.text(0.04, 0.26, textwrap.fill(role, 66), fontsize=11.5, color=MUTED, va="top", linespacing=1.3)
        finish(pdf, figure)

        # apêndice
        figure = plt.figure(figsize=(WIDTH, HEIGHT))
        count[0] += 1
        figure.text(0.06, 0.55, "Apêndice", fontsize=44, fontweight="bold", color=INK)
        figure.text(0.06, 0.45, "Todas as figuras do projeto, para as perguntas.\n"
                    "Não fazem parte dos 10 minutos.", fontsize=18, color=MUTED, va="top")
        finish(pdf, figure)
        for chunk in pairs(existing(root)):
            figure = slide(pdf, count, "Apêndice", chunk[0].section)
            for index, item in enumerate(chunk):
                left = 0.04 + index * 0.48 if len(chunk) == 2 else 0.1
                width = 0.44 if len(chunk) == 2 else 0.8
                image(figure, root / item.path, (left, 0.14, width, 0.66))
                figure.text(left, 0.09, textwrap.fill(f"{item.caption} ({item.path})", 70 if len(chunk) == 2 else 140),
                            fontsize=10, color=MUTED, va="top")
            finish(pdf, figure)
    return count[0]


def infra_limit(evaluation: Path) -> str:
    """Linha do slide de limites: formatos de infraestrutura sinalizados, do infra_check.csv."""
    path = evaluation / "infra_check.csv"
    if not path.is_file():
        return "  o FPR vale para nomes do Tranco, não para toda a infraestrutura de uma rede"
    rows = [r for r in csv.DictReader(path.open(newline="", encoding="utf-8"))
            if r["system"] == "lexical" and r["seed"] == "42"]
    flagged = sum(r["verdict"] == "suspeita" for r in rows)
    return (f"  o FPR vale para nomes do Tranco: {flagged} de {len(rows)} formatos de "
            "infraestrutura testados (ex.: www.ect.ufrn.br) são sinalizados")


def compare(n: Numbers, seed: str) -> str:
    """Frase CharAE × HybridAE tirada dos números, sem eleger "o melhor modelo"."""
    try:
        char = (n.value("lexical", seed, "recall", "suspeitas_laboratorio"),
                n.value("lexical", seed, "fpr", "normais_tranco"))
        hyb = (n.value("hybrid", seed, "recall", "suspeitas_laboratorio"),
               n.value("hybrid", seed, "fpr", "normais_tranco"))
    except KeyError:
        return "Os autoencoders de caracteres encontram muito mais túneis que os baselines."
    sc = n.spread("lexical", "fpr", "normais_tranco")
    sh = n.spread("hybrid", "fpr", "normais_tranco")
    if sc and sh and sc[2] > 1 and sh[2] > 1:
        # Diferença de FPR menor que o desvio entre seeds é a mesma faixa, não uma troca.
        if abs(sc[0] - sh[0]) <= max(sc[1], sh[1]):
            leader = "CharAE" if char[0] >= hyb[0] else "HybridAE"
            return (f"{leader} encontra mais túneis; nos nomes reais os dois erram na mesma faixa "
                    f"(diferença dentro do desvio entre seeds).")
    if char[0] >= hyb[0] and char[1] > hyb[1]:
        return "CharAE encontra mais túneis; HybridAE erra menos em nomes reais. Há uma troca, não um vencedor."
    if hyb[0] >= char[0] and hyb[1] > char[1]:
        return "HybridAE encontra mais túneis; CharAE erra menos em nomes reais. Há uma troca, não um vencedor."
    leader = "CharAE" if char[0] >= hyb[0] else "HybridAE"
    return f"Nesta seed, o {leader} tem mais recall e não mais falsos positivos que o outro autoencoder."


def pairs(figures):
    """Agrupa figuras da mesma seção de duas em duas (largas ficam sozinhas)."""
    chunk = []
    for item in figures:
        if item.wide:
            if chunk:
                yield chunk
                chunk = []
            yield [item]
            continue
        if chunk and chunk[0].section != item.section:
            yield chunk
            chunk = []
        chunk.append(item)
        if len(chunk) == 2:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("doc/apresentacao.pdf"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation-v3"))
    parser.add_argument("--summary", type=Path, default=Path("data/processed/v3/summary.json"))
    args = parser.parse_args()
    pages = build(args.output, args.evaluation, args.summary, Path("."))
    print(f"{args.output}: {pages} páginas (8 de apresentação, créditos e apêndice)")


if __name__ == "__main__":
    main()

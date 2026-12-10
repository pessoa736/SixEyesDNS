"""Lista única das figuras do projeto: README, apêndice dos slides e teste usam esta lista.

O autor pediu que **todas** as figuras estejam no README e na apresentação. O
teste ``tests/test_figure_index.py`` falha se uma figura de ``doc/figures``,
``results/evaluation``, ``results/evaluation-v3`` ou ``results/autoencoder-*`` não estiver aqui, ou se uma
figura daqui não aparecer no README. O apêndice de ``source.slides`` percorre
esta lista na ordem.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Figure:
    path: str
    caption: str
    section: str
    wide: bool = False


MODES = (("lexical", "CharAE"), ("hybrid", "HybridAE"), ("semantic", "DenseAE"))
PER_MODEL = (
    ("losses.png", "perdas de treino e validação, com a melhor época"),
    ("metrics.png", "métricas de validação e teste no limiar P99"),
    ("confusion-matrices.png", "matrizes de confusão da validação e do teste"),
    ("score-distributions.png", "distribuição dos scores com o limiar"),
    ("latent-space.png", "espaço latente projetado em 2D"),
    ("test-samples.png", "exemplos do teste com o erro de reconstrução"),
    ("test-samples-2.png", "mais exemplos do teste"),
)

FIGURES: tuple[Figure, ...] = (
    Figure("doc/figures/pipeline.png", "Pipeline: laboratório, nomes reais, treino, avaliação e demo",
           "Projeto", wide=True),
    Figure("doc/figures/architectures.png", "Arquiteturas: DenseAE, CharAE e HybridAE", "Projeto", wide=True),
    Figure("doc/figures/training.png", "Fluxo de treino e calibração do limiar", "Projeto", wide=True),
    Figure("doc/figures/demo.png", "Fluxo da demonstração e da adaptação (fine-tuning)", "Projeto", wide=True),
    Figure("doc/figures/demo-web.png", "Demo estática no navegador (GitHub Pages)", "Projeto"),
    Figure("doc/figures/roadmap.png", "Fases do projeto", "Projeto", wide=True),
    Figure("results/evaluation-v3/before-after.png",
           "Antes × depois: FPR em nomes reais e recall, v2 × v3, com IC de 95%", "Nomes reais", wide=True),
    Figure("results/evaluation-v3/famous-domains.png", "Domínios famosos: score menos limiar, v2 × v3",
           "Nomes reais"),
    Figure("results/evaluation-v3/infra-check.png",
           "Formatos de infraestrutura: score menos limiar do CharAE", "Nomes reais"),
    Figure("results/evaluation-v3/real-name-strata.png",
           "FPR nos nomes reais por forma do nome, com IC de 95%", "Nomes reais"),
    Figure("results/evaluation-v3/character-errors.png", "Erro por caractere, v2 × v3", "Nomes reais"),
    Figure("results/evaluation-v3/roc-pr-v3.png", "ROC com FPR em escala log e precisão × recall",
           "Resultados", wide=True),
    Figure("results/evaluation-v3/score-distributions-charae-v3.png",
           "Distribuição dos scores do CharAE por subconjunto", "Resultados"),
    Figure("results/evaluation-v3/operating-curve-charae-v3.png",
           "Recall e FPR em função do limiar", "Resultados"),
    Figure("results/evaluation-v3/recall-by-family-charae-v3.png",
           "Recall por família: laboratório × sob domínio real", "Resultados"),
    Figure("results/evaluation-v3/alerts-per-10k.png", "Alertas por 10 mil consultas em prevalência real",
           "Resultados"),
    Figure("results/evaluation-v3/seeds.png", "Variação entre seeds", "Resultados", wide=True),
    Figure("results/evaluation-v3/training-v3.png", "Curvas de treino do v3 em todas as seeds", "Resultados",
           wide=True),
    Figure("results/evaluation/roc-pr.png", "Curvas ROC e PR de todos os sistemas (avaliação padrão)",
           "Avaliação padrão", wide=True),
    Figure("results/evaluation/confusion-matrices.png", "Matrizes de confusão de todos os sistemas",
           "Avaliação padrão", wide=True),
    Figure("results/evaluation/prevalence.png", "Precisão esperada por prevalência", "Avaliação padrão"),
    Figure("results/evaluation/fpr-by-profile.png", "FPR por perfil de normal", "Avaliação padrão"),
    Figure("results/evaluation/recall-by-family.png", "Recall por família de túnel", "Avaliação padrão"),
    Figure("results/evaluation/lofo.png", "Família fora da calibração (leave-one-family-out)",
           "Avaliação padrão"),
    Figure("results/evaluation/explain-attributes.png", "Explicabilidade por atributo",
           "Avaliação padrão"),
    Figure("results/evaluation/explain-characters.png", "Explicabilidade por caractere",
           "Avaliação padrão"),
) + tuple(
    Figure(f"results/autoencoder-{mode}/{name}", f"{label}: {caption}", f"Treino do {label}")
    for mode, label in MODES
    for name, caption in PER_MODEL
)

ROOTS = ("doc/figures", "results/evaluation", "results/evaluation-v3", "results/autoencoder-lexical",
         "results/autoencoder-hybrid", "results/autoencoder-semantic")


def existing(root: Path) -> list[Figure]:
    """Figuras da lista que existem em ``root`` (na ordem da lista)."""
    return [figure for figure in FIGURES if (root / figure.path).is_file()]


def unregistered(root: Path) -> list[str]:
    """PNGs nas pastas de figuras que não estão na lista."""
    known = {figure.path for figure in FIGURES}
    found = []
    for folder in ROOTS:
        for path in sorted((root / folder).glob("*.png")):
            relative = path.relative_to(root).as_posix()
            if relative not in known:
                found.append(relative)
    return found

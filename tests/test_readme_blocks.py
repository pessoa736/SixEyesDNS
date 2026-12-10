"""Os números do README vêm de results/evaluation-v3 (blocos gerados)."""

from pathlib import Path

import pytest

from source import readme_blocks

ROOT = Path(__file__).resolve().parent.parent
EVALUATION = ROOT / "results" / "evaluation-v3"


def test_render_keeps_text_outside_the_markers() -> None:
    text = "a\n<!-- gerado:galeria -->\nvelho\n<!-- /gerado:galeria -->\nb\n"
    out = readme_blocks.render(text, {"galeria": "novo\n"})
    assert out == "a\n<!-- gerado:galeria -->\nnovo\n<!-- /gerado:galeria -->\nb\n"


@pytest.mark.skipif(not (EVALUATION / "robustness.csv").is_file(), reason="sem avaliação do v3")
def test_readme_matches_results() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "<!-- gerado:" not in readme:
        pytest.skip("README ainda sem blocos gerados")
    assert readme_blocks.render(readme, readme_blocks.blocks(ROOT, EVALUATION)) == readme

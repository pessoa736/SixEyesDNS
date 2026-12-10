"""Fumaça das figuras do v3: um dataset-v3 mínimo, modelos de 2 épocas, todas as figuras."""

from pathlib import Path

from source import readme_blocks, real_names, report_figures, robustness, slides


def test_every_figure_is_written(
    minimal_splits: Path, trained_models: dict[str, Path], tmp_path: Path
) -> None:
    ranking = tmp_path / "ranking.csv"
    names = [f"marca{i}.com" for i in range(120)] + ["google.com", "github.com"]
    ranking.write_text("".join(f"{i + 1},{d}\n" for i, d in enumerate(names)), encoding="utf-8")
    splits = tmp_path / "v3"
    real_names.build(minimal_splits, ranking, splits, max_rank=1000)
    models = tmp_path / "models"
    models.mkdir()
    for mode, directory in trained_models.items():
        (models / f"{mode}-s42").symlink_to(directory)
        (models / f"{mode}-s43").symlink_to(directory)
    baseline = next(iter(trained_models.values())).parent
    evaluation = tmp_path / "evaluation"
    robustness.run(splits, models, baseline, evaluation, ranking, bootstrap=10)
    written = report_figures.run(splits, models, baseline, evaluation, tmp_path / "figures")
    names = {path.name for path in written}
    assert {"before-after.png", "alerts-per-10k.png", "famous-domains.png", "seeds.png",
            "roc-pr-v3.png", "score-distributions-charae-v3.png",
            "operating-curve-charae-v3.png", "recall-by-family-charae-v3.png",
            "character-errors.png", "training-v3.png"} <= names
    assert all(path.stat().st_size > 10_000 for path in written)
    pages = slides.build(tmp_path / "slides.pdf", evaluation, tmp_path / "summary.json"
                         if (tmp_path / "summary.json").is_file() else _summary(tmp_path, splits),
                         Path(__file__).resolve().parent.parent)
    assert pages >= 9 and (tmp_path / "slides.pdf").stat().st_size > 50_000
    readme = "x\n<!-- gerado:tabela-v3 -->\nvelho\n<!-- /gerado:tabela-v3 -->\ny\n"
    rendered = readme_blocks.render(readme, readme_blocks.blocks(tmp_path, evaluation))
    assert "velho" not in rendered and "| CharAE |" in rendered and rendered.endswith("y\n")


def _summary(tmp_path: Path, splits: Path) -> Path:
    import json
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"splits": {"train": {"real_domains": 70}}}), encoding="utf-8")
    return path


def test_importing_the_module_does_not_change_global_style() -> None:
    import importlib

    import matplotlib.pyplot as plt

    from source import report_figures

    before = dict(plt.rcParams)
    importlib.reload(report_figures)
    assert plt.rcParams["axes.titlelocation"] == before["axes.titlelocation"]
    assert plt.rcParams["font.size"] == before["font.size"]

    @report_figures.styled
    def inside() -> str:
        return plt.rcParams["axes.titlelocation"]

    assert inside() == "left"
    assert plt.rcParams["axes.titlelocation"] == before["axes.titlelocation"]

"""Toda figura do projeto está na lista única (README e apêndice dos slides usam a lista)."""

from pathlib import Path

from source.figure_index import FIGURES, unregistered

ROOT = Path(__file__).resolve().parent.parent


def test_every_figure_on_disk_is_registered() -> None:
    assert unregistered(ROOT) == []


def test_registry_has_no_duplicates() -> None:
    paths = [figure.path for figure in FIGURES]
    assert len(paths) == len(set(paths))

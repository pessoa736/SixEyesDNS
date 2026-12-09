"""A demo estática (JavaScript) dá os mesmos scores e lê os mesmos logs que o Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from source.export_web import export
from source.features import extract_features
from source.demo import REPLAY_WINDOWS
from source.process_raw import parse_log_line
from source.scoring import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node não instalado")
DOMAINS = [
    "google.com", "www.google.com", "sigaa.ufrn.br", "canary.mail.cobalto.test",
    "aen6dyl46u.eu-west.cdn.cobalto.test", "ddddddddddddddddddddddd.metricsink",
    "6222f8b896.cdn.nuvem", "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com",
    "Fonts.GStatic.com.", "a", "x" * 70 + ".com", "under_score-host.lab",
]
RUNNER = """
const fs = require("fs");
const S = require(process.argv[2]);
const model = S.prepare(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {
  scores: input.domains.map((d) => S.score(model, d).score),
  errors: S.score(model, input.domains[4]).errors,
  names: input.lines.map((l) => S.parseLogLine(l)),
};
process.stdout.write(JSON.stringify(out));
"""


def run_node(model_json: Path, payload: dict) -> dict:
    script = model_json.parent / "runner.js"
    script.write_text(RUNNER, encoding="utf-8")
    assert NODE is not None
    result = subprocess.run(
        [NODE, str(script), str(ROOT / "web" / "sixeyes.js"), str(model_json)],
        input=json.dumps(payload), capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def exported(trained_models: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
             ) -> tuple[Path, Path]:
    directory = trained_models["lexical"]
    path = tmp_path_factory.mktemp("web") / "model.json"
    path.write_text(json.dumps(export(directory, "teste", "")), encoding="utf-8")
    return directory, path


def test_javascript_scores_match_pytorch(exported: tuple[Path, Path]) -> None:
    directory, model_json = exported
    replay = (ROOT / "scripts/demo/replay-example.txt").read_text(encoding="utf-8")
    lines = [line for line in replay.splitlines() if line and not line.startswith("#")]
    out = run_node(model_json, {"domains": DOMAINS, "lines": lines})
    loaded = load_checkpoint(directory)
    rows = [{k: str(v) for k, v in extract_features(d).items()} for d in DOMAINS]
    expected = np.asarray(loaded.score(rows), dtype=float)
    assert np.max(np.abs(np.asarray(out["scores"]) - expected)) < 1e-4
    assert len(out["errors"]) == len("aen6dyl46u.eu-west.cdn.cobalto")
    python_names = []
    for line in lines:
        entry = parse_log_line(line, REPLAY_WINDOWS)
        python_names.append(entry.query if entry else None)
    javascript_names = [name.rstrip(".").lower() if name else None for name in out["names"]]
    assert javascript_names == python_names


def test_export_refuses_models_that_the_demo_cannot_run(
    trained_models: dict[str, Path]
) -> None:
    with pytest.raises(ValueError, match="só exporta o CharAE"):
        export(trained_models["hybrid"], "x", "")

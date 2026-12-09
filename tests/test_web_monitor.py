"""Monitor ao vivo da demo estática: cenários reproduzíveis, leitor de linhas e regra de alerta."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")
V3 = ROOT / "web" / "models" / "v3.json"
pytestmark = pytest.mark.skipif(NODE is None, reason="node não instalado")

RUNNER = r"""
const fs = require("fs");
const S = require(process.argv[2] + "/sixeyes.js");
const M = require(process.argv[2] + "/monitor.js");
const task = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};

if (task.kind === "scenarios") {
  for (const name of Object.keys(M.SCENARIOS)) {
    const a = M.createScenario(name, { seed: 7, start: 0 });
    const b = M.createScenario(name, { seed: 7, start: 0 });
    const events = [];
    for (let i = 0; i < 1500; i++) {
      const e = a.next();
      if (e.line !== b.next().line) throw new Error("cenário não reproduzível: " + name);
      events.push({ time: e.time, attack: e.attack, entry: M.parseEntry(e.line) });
    }
    out[name] = events;
  }
}

if (task.kind === "engine") {
  const engine = new M.AlertEngine({ minUnique: 3, windowSeconds: 10 });
  const ev = (time, domain, suspicious = true, zone = "t.zona") =>
    engine.observe({ time, domain, zone, client: "10.0.0.9", score: 9, suspicious, threshold: 2 });
  const log = [];
  log.push(!!ev(0, "a.t.zona").opened, !!ev(1, "a.t.zona").opened, !!ev(2, "b.t.zona").opened);
  log.push(!!ev(3, "x.t.zona", false).opened);           // normal não conta
  log.push(!!ev(20, "c.t.zona").opened);                 // a e b saíram da janela
  log.push(!!ev(21, "d.t.zona").opened, !!ev(22, "e.t.zona").opened); // abre
  const first = engine.alerts[0];
  log.push(!!ev(23, "f.t.zona").updated, first.domains.size);
  log.push(!!ev(23, "g.outra", true, "outra").opened);   // outra zona, contagem própria
  engine.setStatus(first.id, "em análise");
  log.push(!!ev(24, "h.t.zona").updated);                // em análise continua recebendo
  engine.setStatus(first.id, "resolvido");
  log.push(!!ev(25, "i.t.zona").opened, !!ev(26, "j.t.zona").opened, !!ev(27, "k.t.zona").opened);
  out.log = log;
  out.alerts = engine.alerts.length;
}

if (task.kind === "model") {
  const model = S.prepare(JSON.parse(fs.readFileSync(task.model, "utf8")));
  const cache = new Map();
  for (const [name, seconds] of task.runs) {
    const scenario = M.createScenario(name, { seed: 42, start: 0 });
    const engine = new M.AlertEngine({ minUnique: 5, windowSeconds: 60 });
    let attacks = 0, flaggedAttacks = 0, normals = 0, flaggedNormals = 0;
    for (;;) {
      const e = scenario.next();
      if (e.time > seconds) break;
      const p = M.parseEntry(e.line);
      let r = cache.get(p.domain);
      if (!r) { r = S.score(model, p.domain); cache.set(p.domain, r); }
      if (e.attack) { attacks++; flaggedAttacks += r.suspicious; } else { normals++; flaggedNormals += r.suspicious; }
      engine.observe({ ...p, time: e.time, score: r.score, suspicious: r.suspicious, threshold: r.threshold });
    }
    out[name] = { zones: engine.alerts.map((a) => a.zone), opened: engine.alerts.map((a) => a.openedAt),
                  attacks, flaggedAttacks, normals, flaggedNormals };
  }
}
process.stdout.write(JSON.stringify(out));
"""


def run(task: dict, tmp_path: Path) -> dict:
    script = tmp_path / "runner.js"
    script.write_text(RUNNER, encoding="utf-8")
    assert NODE is not None
    result = subprocess.run([NODE, str(script), str(ROOT / "web")], input=json.dumps(task),
                            capture_output=True, text=True, check=True, timeout=300)
    return json.loads(result.stdout)


def test_scenarios_are_reproducible_and_readable(tmp_path: Path) -> None:
    out = run({"kind": "scenarios"}, tmp_path)
    for name, events in out.items():
        assert all(e["entry"] is not None for e in events), name
        times = [e["time"] for e in events]
        assert times == sorted(times), name
    burst = [e for e in out["exfiltracao"] if e["attack"]]
    assert burst and {e["entry"]["zone"] for e in burst} == {"t.syncfeed"}
    assert {e["entry"]["client"] for e in burst} == {"10.0.0.37"}
    assert {e["entry"]["type"] for e in burst} == {"TXT"}
    assert not any(e["entry"]["client"] == "10.0.0.37" for e in out["exfiltracao"] if not e["attack"])
    slow = [e["time"] for e in out["lento"] if e["attack"]]
    assert min(b - a for a, b in zip(slow, slow[1:])) >= 14
    assert not any(e["attack"] for e in out["normal"])


def test_alert_rule_counts_unique_names_in_a_window(tmp_path: Path) -> None:
    out = run({"kind": "engine"}, tmp_path)
    assert out["log"] == [
        False, False, False,  # a, a de novo (não conta) e b: 2 únicos
        False,                # consulta normal
        False,                # c sozinho: a e b expiraram
        False, True,          # d, e: 3 únicos em 10 s, abre
        True, 4,              # f entra no alerta aberto
        False,                # outra zona não herda a contagem
        True,                 # em análise ainda recebe
        False, False, True,   # resolvido: precisa de 3 novos para reabrir
    ]
    assert out["alerts"] == 2


@pytest.mark.skipif(not V3.is_file(), reason="web/models/v3.json não exportado")
def test_published_v3_alerts_only_on_the_tunnel(tmp_path: Path) -> None:
    runs = [["exfiltracao", 150], ["lento", 400], ["normal", 400]]
    out = run({"kind": "model", "model": str(V3), "runs": runs}, tmp_path)
    exfiltration = out["exfiltracao"]
    assert exfiltration["zones"] == ["t.syncfeed"]
    assert 25 <= exfiltration["opened"][0] <= 40  # a rajada começa aos 25 s
    assert exfiltration["flaggedNormals"] == 0
    assert out["normal"]["zones"] == []
    # túnel lento: uma consulta a cada ~20 s nunca junta 5 na janela de 60 s
    assert out["lento"]["zones"] == [] and out["lento"]["attacks"] >= 15

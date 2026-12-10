"""Exporta checkpoints do CharAE para a demo estática (``web/``), sem servidor.

O GitHub Pages só serve arquivos: a inferência roda no navegador, em
JavaScript puro (``web/sixeyes.js``). Este módulo percorre o modelo na ordem do
``forward`` e grava uma lista de operações (embedding, conv1d, linear, ativações,
achatar e desachatar) com os pesos em float32 little-endian e base64, mais o que
o score precisa: vocabulário, janela, média e desvio do CE dos normais da
validação e o limiar P99. O teste ``tests/test_web_parity.py`` roda o
JavaScript no Node e compara os scores com os do PyTorch.

Só o modo ``lexical`` é exportado: o híbrido exigiria portar os 42 atributos e o
scaler, e a demo compara a mesma arquitetura com dados diferentes (v2 × v3).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from torch import nn

from .models import CharAutoencoder
from .scoring import load_checkpoint


def tensor(array) -> dict[str, object]:
    values = np.ascontiguousarray(array.detach().cpu().numpy(), dtype="<f4")
    return {"shape": list(values.shape), "data": base64.b64encode(values.tobytes()).decode()}


def sequence_ops(modules: nn.Sequential) -> list[dict[str, object]]:
    """Operações de um ``nn.Sequential`` em modo de avaliação (dropout some)."""
    ops: list[dict[str, object]] = []
    for module in modules:
        if isinstance(module, nn.Conv1d):
            if module.dilation != (1,) or module.groups != 1:
                raise ValueError(f"Conv1d sem suporte na demo: {module}")
            ops.append({"op": "conv1d", "weight": tensor(module.weight),
                        "bias": tensor(module.bias), "stride": module.stride[0],
                        "padding": module.padding[0]})
        elif isinstance(module, nn.Linear):
            ops.append({"op": "linear", "weight": tensor(module.weight),
                        "bias": tensor(module.bias)})
        elif isinstance(module, nn.ReLU):
            ops.append({"op": "relu"})
        elif isinstance(module, nn.Tanh):
            ops.append({"op": "tanh"})
        elif isinstance(module, nn.Unflatten):
            ops.append({"op": "unflatten", "shape": list(module.unflattened_size)})
        elif isinstance(module, nn.Dropout):
            continue
        else:
            raise ValueError(f"Camada sem suporte na demo: {module}")
    return ops


def export(model_dir: Path, name: str, description: str) -> dict[str, object]:
    loaded = load_checkpoint(model_dir)
    model = loaded.model
    if not isinstance(model, CharAutoencoder):
        raise ValueError(f"{model_dir}: a demo estática só exporta o CharAE (modo lexical)")
    checkpoint = loaded.checkpoint
    ops: list[dict[str, object]] = [
        {"op": "embedding", "weight": tensor(model.embedding.weight)},
        {"op": "transpose"},
        *sequence_ops(model.char_encoder),
        {"op": "flatten"},
        *sequence_ops(model.latent),
        *sequence_ops(model.char_decoder),
    ]
    return {
        "name": name,
        "description": description,
        "architecture": checkpoint["architecture"],
        "vocabulary": list(checkpoint["vocabulary"]),
        "max_length": int(checkpoint["max_length"]),
        "threshold": float(checkpoint["threshold"]),
        "text_mean": float(checkpoint["text_mean"]),
        "text_std": float(checkpoint["text_std"]),
        "ops": ops,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="NOME=DIR",
                        help="checkpoint a exportar, ex.: v3=results/autoencoder-lexical")
    parser.add_argument("--description", action="append", default=[], metavar="NOME=TEXTO")
    parser.add_argument("--output-dir", type=Path, default=Path("web/models"))
    args = parser.parse_args()
    descriptions = dict(item.split("=", 1) for item in args.description)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for item in args.model:
        name, _, directory = item.partition("=")
        data = export(Path(directory), name, descriptions.get(name, ""))
        path = args.output_dir / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"{path}: {path.stat().st_size / 1024:.0f} KiB, limiar {data['threshold']:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Baixa o recorte do ranking Tranco usado pelo dataset-v3 (lista JZW4Y, top 100.000)
# e monta os splits em data/processed/v3/splits. Os nomes ficam fora do Git:
# só o summary.json é versionado. Fonte e licenças: data/external/README.md.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
LIST_ID="${TRANCO_LIST_ID:-JZW4Y}"
OUT="data/external/tranco_top100k.csv"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ "$PYTHON_BIN" == "python" && -x "$ROOT_DIR/.venv-amd/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv-amd/bin/python"
fi

if [[ ! -f "$OUT" ]]; then
    echo "Baixando a lista Tranco $LIST_ID (top 100.000)..."
    curl -fsSL "https://tranco-list.eu/download/$LIST_ID/100000" | tr -d '\r' > "$OUT.tmp"
    mv "$OUT.tmp" "$OUT"
fi
"$PYTHON_BIN" -m source.real_names --ranking "$OUT" "$@"

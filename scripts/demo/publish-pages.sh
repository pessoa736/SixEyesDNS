#!/usr/bin/env bash
# Publica a demo estática (web/) no GitHub Pages pela branch gh-pages.
# Não usa GitHub Actions: o `git subtree split` transforma a história de web/
# numa branch cuja raiz é a própria pasta, e o Pages serve essa branch.
# O split é determinístico, então publicar de novo (de qualquer branch que
# contenha os mesmos commits de web/) é sempre fast-forward, sem --force.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
REF="${1:-HEAD}"
for file in web/index.html web/sixeyes.js web/models/index.json; do
    git cat-file -e "$REF:$file" || { echo "Erro: $file não está commitado em $REF" >&2; exit 1; }
done
SPLIT="$(git subtree split --prefix web "$REF")"
git push origin "$SPLIT:refs/heads/gh-pages"
echo "Publicado $SPLIT em gh-pages: https://pessoa736.github.io/SixEyesDNS/"

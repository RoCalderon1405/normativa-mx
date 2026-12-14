#!/usr/bin/env bash
# Download the public law PDFs from the Cámara de Diputados.
set -euo pipefail
mkdir -p data/pdfs
for law in LPAB LIC LPDUSF LRAF; do
  curl -fsSL "https://www.diputados.gob.mx/LeyesBiblio/pdf/${law}.pdf" -o "data/pdfs/${law}.pdf"
  echo "downloaded ${law}"
done

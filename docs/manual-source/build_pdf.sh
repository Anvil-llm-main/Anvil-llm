#!/usr/bin/env bash
# Build the printable Anvil-LLM User Manual PDF from the HTML source.
# Usage (from anywhere):
#   docs/manual-source/build_pdf.sh
#       writes docs/Anvil-LLM-User-Manual-v1.8.1.pdf
#   docs/manual-source/build_pdf.sh /path/to/custom-output.pdf
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_HTML="$SCRIPT_DIR/anvil-user-manual.html"
OUT_PDF="${1:-$SCRIPT_DIR/../Anvil-LLM-User-Manual-v1.8.1.pdf}"
mkdir -p "$(dirname "$OUT_PDF")"
OUT_PDF="$(cd "$(dirname "$OUT_PDF")" && pwd)/$(basename "$OUT_PDF")"

CHROME_BIN="$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)"
if [[ -z "$CHROME_BIN" ]]; then
  echo "Error: google-chrome or chromium is required to render the PDF." >&2
  exit 1
fi

echo "==> Rendering $SRC_HTML -> $OUT_PDF"
"$CHROME_BIN" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --print-to-pdf="$OUT_PDF" \
  --print-to-pdf-no-header \
  "file://$SRC_HTML"

if command -v pdfinfo >/dev/null 2>&1; then
  pdfinfo "$OUT_PDF" | grep -E 'Title|Pages|Page size|File size' || true
fi
echo "==> Done: $OUT_PDF"

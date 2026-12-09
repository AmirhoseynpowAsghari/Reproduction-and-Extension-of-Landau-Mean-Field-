#!/usr/bin/env bash
# Download the article PDF into papers/.  Requires outbound internet access to arxiv.org
# (not available in the sandbox where this project was produced).
set -euo pipefail
cd "$(dirname "$0")"
curl -sSL -o paper_arxiv_2602.05212.pdf https://arxiv.org/pdf/2602.05212
echo "saved $(pwd)/paper_arxiv_2602.05212.pdf"

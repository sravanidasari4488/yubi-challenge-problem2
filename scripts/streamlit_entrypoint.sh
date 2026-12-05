#!/bin/sh
set -eu
PORT_VALUE="${PORT:-8501}"
exec streamlit run src/yubi_valuation/app/streamlit_main.py \
  --server.address 0.0.0.0 \
  --server.port "${PORT_VALUE}" \
  --browser.gatherUsageStats false

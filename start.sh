#!/bin/sh
# FastAPI on 8000 (internal), Streamlit on 7860 (the single port a Hugging Face Space exposes).
set -e
uvicorn app.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!
for i in $(seq 1 30); do
  python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null && break
  sleep 1
done
trap 'kill $API_PID' EXIT
streamlit run app/ui.py --server.address 0.0.0.0 --server.port 7860 \
  --server.enableXsrfProtection false --server.enableCORS false --server.headless true

#!/bin/sh
# Usage: entrypoint app | api | <any command>
set -e
case "$1" in
  app)
    exec streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false
    ;;
  api)
    if [ -z "$COPILOT_API_KEY" ]; then
      echo "COPILOT_API_KEY must be set to run the API in a container." >&2
      exit 1
    fi
    exec uvicorn app.api:api --host 0.0.0.0 --port 8000
    ;;
  *)
    exec "$@"
    ;;
esac

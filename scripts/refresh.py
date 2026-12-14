"""Refresh all data and retrain. Run monthly (see .github/workflows/refresh.yml)."""
from pif import pipeline, realdata, train

if __name__ == "__main__":
    pipeline.main(force=True)
    realdata.main()
    train.main()

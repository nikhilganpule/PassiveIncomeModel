"""Refresh all data and retrain. Run monthly (see .github/workflows/refresh.yml)."""
from pif import market, pipeline, realdata, train

if __name__ == "__main__":
    pipeline.main(force=True)
    market.main()
    realdata.main()
    train.main()

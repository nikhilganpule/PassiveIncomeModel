"""Refresh all data and retrain. Run monthly (see .github/workflows/refresh.yml)."""
from pif import benchmarks, market, pipeline, realdata, train, validate

if __name__ == "__main__":
    pipeline.main(force=True)
    benchmarks.main()
    market.main()
    realdata.main()
    train.main()
    validate.main()

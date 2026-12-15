from pif import validate
from pif.businesses import BENCH, BY_KEY, closure_rate


def test_committed_data_passes_validation():
    assert validate.check() == []


def test_benchmarks_applied():
    assert BENCH["financial"]["index"]["sd"] > 0.1
    assert BY_KEY["index"].base_roi == BENCH["financial"]["index"]["expected"]
    assert 0.03 < closure_rate(BY_KEY["laundromat"]) < 0.2
    assert closure_rate(BY_KEY["index"]) is None

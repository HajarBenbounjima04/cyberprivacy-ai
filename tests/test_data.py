from src.data.check_leakage import check

def test_no_leakage_and_spans():
    assert check() == []

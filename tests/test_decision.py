from shared.decision import decide


def test_decision_bands():
    assert decide(0.10) == "allow"
    assert decide(0.40) == "review"
    assert decide(0.90) == "block"

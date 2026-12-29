from shared.quality import validate_transaction


def test_valid_transaction():
    ok, errors = validate_transaction(
        {
            "event_id": "e1",
            "user_id": "u-1",
            "amount": 12.5,
            "merchant_category": "grocery",
            "country": "US",
            "device_risk": 0.2,
            "hour": 11,
        }
    )
    assert ok is True
    assert errors == []


def test_rejects_bad_country_and_amount():
    ok, errors = validate_transaction(
        {
            "event_id": "e1",
            "user_id": "u-1",
            "amount": -4,
            "merchant_category": "grocery",
            "country": "USA",
            "device_risk": 1.4,
            "hour": 30,
        }
    )
    assert ok is False
    assert len(errors) >= 3

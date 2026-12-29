from shared.features import build_features, label_from_rules, vector_to_row
from shared.schemas import FEATURE_COLUMNS, TransactionEvent


def test_build_features_shape():
    event = TransactionEvent(
        event_id="e1",
        user_id="u-1",
        amount=120.5,
        merchant_category="electronics",
        country="NG",
        device_risk=0.8,
        hour=3,
    )
    fv = build_features(event, user_txn_count_1h=2, user_amount_sum_1h=200, user_avg_amount_24h=100)
    row = vector_to_row(fv)
    assert set(row.keys()) == set(FEATURE_COLUMNS)
    assert row["merchant_electronics"] == 1.0
    assert row["country_high_risk"] == 1.0
    assert row["amount"] == 120.5
    assert row["night_txn"] == 1.0
    assert row["amount_to_avg_ratio"] == 1.205
    assert row["merchant_risk"] == 0.75


def test_high_velocity_flag():
    event = TransactionEvent(
        event_id="e3",
        user_id="u-3",
        amount=40,
        merchant_category="grocery",
        country="US",
        device_risk=0.1,
        hour=14,
    )
    row = vector_to_row(build_features(event, user_txn_count_1h=8, user_avg_amount_24h=40))
    assert row["high_velocity"] == 1.0
    assert row["night_txn"] == 0.0


def test_label_rules_high_risk():
    event = TransactionEvent(
        event_id="e2",
        user_id="u-2",
        amount=900,
        merchant_category="electronics",
        country="NG",
        device_risk=0.9,
        hour=2,
    )
    assert label_from_rules(event) == 1

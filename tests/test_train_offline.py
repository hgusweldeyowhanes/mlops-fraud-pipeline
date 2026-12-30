from pathlib import Path

import joblib

from services.trainer.train import train_and_register


def test_offline_train(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    import services.trainer.train as train_mod

    train_mod.ARTIFACTS = Path(tmp_path)
    meta = train_and_register(offline=True)
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "challenger.joblib").exists()
    assert (tmp_path / "reference_stats.json").exists()
    assert (tmp_path / "model_card.json").exists()
    assert (tmp_path / "history.jsonl").exists()
    bundle = joblib.load(tmp_path / "model.joblib")
    assert "threshold" in bundle
    assert "cost_threshold" in bundle
    assert "baseline_means" in bundle
    assert 0.2 <= float(bundle["threshold"]) <= 0.8
    assert meta["metrics"]["roc_auc"] > 0.5
    assert "pr_auc" in meta["metrics"]
    assert "ece" in meta["metrics"]
    assert "comparison" in meta and "hgb" in meta["comparison"]
    assert "ensemble" in meta["comparison"]
    assert "slice_metrics" in meta
    assert "calibration_bins" in meta
    assert "feature_importances" in meta

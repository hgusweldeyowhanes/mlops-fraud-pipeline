from services.drift_monitor.main import _psi
from shared.drift import ks_from_hist, psi


def test_psi_identical_is_near_zero():
    hist = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    assert _psi(hist, hist) < 0.01
    assert psi(hist, hist) < 0.01


def test_psi_diverged_is_positive():
    expected = [50, 30, 10, 5, 5, 0, 0, 0, 0, 0]
    actual = [0, 0, 0, 0, 0, 5, 5, 10, 30, 50]
    assert _psi(expected, actual) > 0.5
    assert ks_from_hist(expected, actual) > 0.4

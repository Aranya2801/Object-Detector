import numpy as np
import pytest

from objdet.corruptions import CORRUPTIONS, corrupt
from objdet.restore import Gates, estimate_noise, haze_score, mean_luma, restore


@pytest.fixture
def img():
    # smooth gradient + a few rectangles, so there are edges but little texture
    rng = np.random.default_rng(0)
    h, w = 240, 320
    x = np.zeros((h, w, 3), np.uint8)
    x[..., 0] = np.linspace(40, 200, w)[None, :]
    x[..., 1] = np.linspace(60, 180, h)[:, None]
    x[..., 2] = 15  # keeps the dark channel low, like a normal photo
    for _ in range(6):
        x0, y0 = rng.integers(0, w - 60), rng.integers(0, h - 60)
        x[y0:y0 + 50, x0:x0 + 50] = rng.integers(0, 255, 3)
    return x


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruption_shape_dtype_and_determinism(img, name):
    a = corrupt(img, name, 3, "000001")
    b = corrupt(img, name, 3, "000001")
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, img)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_severity_increases_damage(img, name):
    err = [np.abs(corrupt(img, name, s, "x").astype(float) - img).mean() for s in (1, 3, 5)]
    assert err[0] < err[2]


def test_clean_is_passthrough(img):
    assert corrupt(img, "clean", 0) is img
    with pytest.raises(ValueError):
        corrupt(img, "haze", 7)


def test_noise_estimator_tracks_sigma(img):
    est = [estimate_noise(corrupt(img, "gaussian_noise", s, "x")) for s in (1, 3, 5)]
    assert estimate_noise(img) < 2.0
    assert est[0] < est[1] < est[2]


def test_low_light_and_haze_estimators(img):
    assert mean_luma(corrupt(img, "low_light", 3, "x")) < mean_luma(img)
    assert haze_score(corrupt(img, "haze", 3, "x")) > haze_score(img)


def test_restore_leaves_clean_image_alone(img):
    out, log = restore(img)
    assert log.applied == []
    assert out is img


def test_restore_routes_each_corruption(img):
    _, log = restore(corrupt(img, "gaussian_noise", 4, "x"))
    assert "denoise" in log.applied
    _, log = restore(corrupt(img, "haze", 4, "x"))
    assert "dehaze" in log.applied
    _, log = restore(corrupt(img, "low_light", 4, "x"))
    assert "brighten" not in log.applied
    _, log = restore(corrupt(img, "low_light", 4, "x"), Gates(lift_dark=True))
    assert "brighten" in log.applied

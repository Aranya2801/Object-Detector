"""Image corruptions at 5 severity levels.

Noise, JPEG and blur loosely follow the ImageNet-C settings (Hendrycks &
Dietterich, 2019). Low light and haze are my own physically-motivated
versions since those are the two I actually care about for outdoor cameras:

  low light: scale down exposure, add shot noise (Poisson) + read noise,
             then apply a camera-like gamma
  haze:      atmospheric scattering model I = J*t + A*(1-t), with
             transmission falling off towards the top of the frame
             (crude depth proxy: things higher up are usually further away)

All functions take/return uint8 BGR images (OpenCV order) and are
deterministic given the rng.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

SEVERITIES = (1, 2, 3, 4, 5)


def _to_float(img):
    return img.astype(np.float32) / 255.0


def _to_uint8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def gaussian_noise(img, severity, rng):
    sigma = [0.04, 0.06, 0.08, 0.11, 0.15][severity - 1]
    x = _to_float(img)
    return _to_uint8(x + rng.normal(0, sigma, x.shape).astype(np.float32))


def motion_blur(img, severity, rng):
    length = [5, 9, 13, 17, 23][severity - 1]
    angle = rng.uniform(0, 180)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def jpeg(img, severity, rng=None):
    q = [25, 18, 15, 10, 7][severity - 1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def low_light(img, severity, rng):
    # (exposure scale, photons at full white, read noise std)
    scale, photons, read = [
        (0.40, 400, 0.004),
        (0.25, 250, 0.006),
        (0.15, 150, 0.008),
        (0.09, 100, 0.010),
        (0.05, 60, 0.012),
    ][severity - 1]
    lin = _to_float(img) ** 2.2              # undo display gamma
    lin = lin * scale
    lin = rng.poisson(lin * photons).astype(np.float32) / photons
    lin = lin + rng.normal(0, read, lin.shape).astype(np.float32)
    return _to_uint8(np.clip(lin, 0, 1) ** (1 / 2.2))


def haze(img, severity, rng=None):
    t_bottom, t_top = [
        (0.85, 0.65), (0.75, 0.50), (0.65, 0.38), (0.55, 0.28), (0.45, 0.20),
    ][severity - 1]
    A = 0.92
    h, w = img.shape[:2]
    t = np.linspace(t_top, t_bottom, h, dtype=np.float32)[:, None, None]
    x = _to_float(img)
    return _to_uint8(x * t + A * (1 - t))


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "motion_blur": motion_blur,
    "jpeg": jpeg,
    "low_light": low_light,
    "haze": haze,
}


def seed_for(image_id: str, name: str, severity: int) -> int:
    # stable across runs and python versions (hash() is salted per process)
    h = hashlib.md5(f"{image_id}|{name}|{severity}".encode()).hexdigest()
    return int(h[:8], 16)


def corrupt(img, name: str, severity: int, image_id: str = "") -> np.ndarray:
    if name in ("clean", None) or severity == 0:
        return img
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be 1-5, got {severity}")
    rng = np.random.default_rng(seed_for(image_id, name, severity))
    return CORRUPTIONS[name](img, severity, rng)

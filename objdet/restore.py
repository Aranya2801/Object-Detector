"""Blind, classical image restoration in front of the detector.

The question I wanted to answer: if a camera feed is degraded, can cheap
non-learned preprocessing win back detection accuracy, without hurting
accuracy on images that were fine to begin with?

Each degradation has a cheap no-reference estimator. Restoration only runs
when the estimator crosses a threshold. The thresholds were picked with
scripts/calibrate_gates.py on VOC07 test images that are NOT in the
evaluation subset.

  noise -> Immerkaer (1996) noise estimate, edge pixels masked out -> non-local means
  dark  -> mean luminance                                -> denoise (no brightening!)
  haze  -> dark channel prior statistic (He et al. 2009) -> DCP dehazing
  blur  -> variance of Laplacian                         -> unsharp mask (off by default)

Two things I tried that made detection worse, kept as switches so the
ablation can be reproduced:
  - gamma-lifting dark images (lift_dark=True). The detector does better on
    the dark noisy image than on a brightened, even noisier one.
  - unsharp masking blurry images (sharpen_blur=True).
JPEG artifacts get nothing; I couldn't find a cheap fix that helped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------- estimators

def estimate_noise(img, keep: float = 0.5) -> float:
    """Noise std in 0-255 units.

    Immerkaer, 'Fast Noise Variance Estimation' (1996), but averaged only over
    the flattest `keep` fraction of pixels (by Sobel magnitude). The plain
    version mistakes texture for noise: on clean VOC images its 90th
    percentile was 9.2, higher than the median for the mildest noise level
    (8.6). With keep=0.5 those become 5.2 vs 7.4.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    conv = np.abs(cv2.filter2D(gray, -1, M, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    if keep < 1.0:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        g = np.hypot(gx, gy)[1:-1, 1:-1]
        conv = conv[g <= np.quantile(g, keep)]
    return float(np.sqrt(np.pi / 2) * conv.mean() / 6.0)


def mean_luma(img) -> float:
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255.0)


def dark_channel(img, patch: int = 15) -> np.ndarray:
    mn = img.min(axis=2)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(mn, k)


def haze_score(img) -> float:
    """Median of the dark channel, 0-1. Haze-free outdoor images sit near 0."""
    return float(np.median(dark_channel(img)) / 255.0)


def sharpness(img) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ------------------------------------------------------------------- fixers

def _guided_filter(guide, src, r, eps):
    mean = lambda x: cv2.boxFilter(x, cv2.CV_64F, (r, r))
    mI, mp = mean(guide), mean(src)
    a = (mean(guide * src) - mI * mp) / (mean(guide * guide) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * guide + mean(b)


def dehaze_dcp(img, omega: float = 0.9, t_min: float = 0.15) -> np.ndarray:
    x = img.astype(np.float64) / 255.0
    dark = dark_channel(img).astype(np.float64) / 255.0
    # atmospheric light: mean colour of the brightest 0.1% dark-channel pixels
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = x.reshape(-1, 3)[idx].mean(axis=0)
    norm = (x / np.maximum(A, 1e-3) * 255).clip(0, 255).astype(np.uint8)
    t = 1.0 - omega * dark_channel(norm).astype(np.float64) / 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    t = _guided_filter(gray, t, r=41, eps=1e-3)
    J = (x - A) / np.maximum(t, t_min)[..., None] + A
    return (J.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def brighten(img, target: float = 0.42) -> np.ndarray:
    m = max(mean_luma(img), 1e-3)
    gamma = np.clip(np.log(target) / np.log(m), 0.25, 1.0)
    lut = ((np.arange(256) / 255.0) ** gamma * 255 + 0.5).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def denoise(img, sigma: float, k: float = 0.7) -> np.ndarray:
    """Non-local means with h = k * sigma.

    k came from scripts/sweep_denoise.py on calibration images: 0.7 for
    gaussian noise, 0.5 for low light. Stronger filtering looks nicer to a
    human but wipes out the small objects the detector needs.
    """
    h = float(np.clip(k * sigma, 1, 30))
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def unsharp(img, amount: float = 0.8, radius: float = 2.0) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ------------------------------------------------------------------ pipeline

@dataclass
class Gates:
    # thresholds from scripts/calibrate_gates.py (results/gate_calibration.json)
    noise_sigma: float = 5.45
    dark_luma: float = 0.31
    haze_dark: float = 0.25
    blur_var: float = 289.0
    lift_dark: bool = False      # ablation: gamma-lift dark images
    sharpen_blur: bool = False   # ablation: unsharp mask blurry images


@dataclass
class RestoreLog:
    applied: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    ms: float = 0.0


def restore(img, gates: Gates = Gates()) -> tuple[np.ndarray, RestoreLog]:
    t0 = time.perf_counter()
    log = RestoreLog()
    s = log.stats
    s["luma"] = mean_luma(img)
    out = img

    dark = s["luma"] < gates.dark_luma
    if dark and gates.lift_dark:
        out = brighten(out)
        log.applied.append("brighten")
    elif not dark:
        # dark images have a high dark channel almost by definition,
        # so the haze test only makes sense on normally exposed ones
        s["haze"] = haze_score(out)
        if s["haze"] > gates.haze_dark:
            out = dehaze_dcp(out)
            log.applied.append("dehaze")

    s["noise"] = estimate_noise(out)
    # low light always means shot noise, even when its amplitude in 0-255
    # units is small because the whole image is dim
    if dark:
        out = denoise(out, s["noise"], k=0.5)
        log.applied.append("denoise")
    elif s["noise"] > gates.noise_sigma:
        out = denoise(out, s["noise"], k=0.7)
        log.applied.append("denoise")
    elif gates.sharpen_blur:
        s["sharpness"] = sharpness(out)
        if s["sharpness"] < gates.blur_var:
            out = unsharp(out)
            log.applied.append("sharpen")

    log.ms = (time.perf_counter() - t0) * 1000
    return out, log

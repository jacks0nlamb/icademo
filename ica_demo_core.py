"""Original numerical helpers, extracted unchanged; no offline plotting imports."""

import numpy as np

from scipy.optimize import linear_sum_assignment

NAMES = ["Brain alpha", "Brain theta", "Eye blink", "Muscle burst"]

def make_sources(fs=250, seconds=6.0, seed=18):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    # Brain rhythms with slow amplitude modulation.
    alpha = (0.8 + 0.2*np.sin(2*np.pi*0.25*t)) * np.sin(2*np.pi*10*t + 0.3)
    theta = (0.65 + 0.30*np.sin(2*np.pi*0.18*t + 1)) * np.sin(2*np.pi*6*t)
    # Ocular component: broad, slow blink deflections.
    blink = np.zeros_like(t)
    for center, amp, width in [(1.0, 2.8, .075), (2.6, -2.3, .09),
                               (4.05, 2.5, .07), (5.15, -2.0, .085)]:
        blink += amp * np.exp(-0.5*((t-center)/width)**2)
    # Muscle burst: high-frequency activity localized in time.
    env = np.exp(-0.5*((t-3.65)/0.38)**2) + 0.8*np.exp(-0.5*((t-5.45)/0.25)**2)
    muscle = env * (0.7*np.sin(2*np.pi*38*t) + 0.45*np.sin(2*np.pi*47*t+0.5)
                    + 0.18*rng.standard_normal(t.size))
    return t, np.vstack([alpha, theta, blink, muscle])

def symmetric_decorrelation(w):
    vals, vecs = np.linalg.eigh(w @ w.T)
    vals = np.maximum(vals, 1e-12)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T @ w

def standardized_logcosh(y):
    y = y - y.mean(axis=1, keepdims=True)
    y = y / (y.std(axis=1, keepdims=True) + 1e-12)
    return np.mean(np.log(np.cosh(np.clip(y, -15, 15))), axis=1)

def negentropy_proxy(y):
    """Absolute log-cosh contrast from the unit Gaussian reference."""
    gaussian_reference = 0.3745672075
    return np.abs(standardized_logcosh(y) - gaussian_reference)

def match_components(y, sources):
    """Reorder/sign components to best match known synthetic sources (visualization only)."""
    ys = y / (y.std(axis=1, keepdims=True) + 1e-12)
    ss = sources / (sources.std(axis=1, keepdims=True) + 1e-12)
    corr = np.corrcoef(np.vstack([ys, ss]))[:len(ys), len(ys):]
    rows, cols = linear_sum_assignment(-np.abs(corr))
    order = rows[np.argsort(cols)]
    out = ys[order].copy()
    cc = corr[order, np.arange(len(order))]
    out *= np.sign(cc)[:, None]
    return out, np.abs(cc), order

#!/usr/bin/env python3
"""
Measures how well the importance buffers reproduce the target distributions.

Metrics
-------
1D / circular
    MAPE = 100 * mean(|CDF(x) - ECDF(x)| / CDF(x)) evaluated at the sample points, averaged over
    the iterations. Optionally the Anderson-Darling, Cramer-von Mises and Kolmogorov-Smirnov tests.

2D / 3D / 4D / 5D
    joint      MAPE of the joint CDF against the joint ECDF, evaluated at the corners of a regular
               lattice and weighted by the reference probability of the lattice cells.
    marginal   the 1D MAPE of every axis marginal (and their mean).
    The three tests are evaluated on the axis marginals.

    The reference CDFs are obtained by numerical integration of the densities, which are
    re-implemented here with the very same parameters as in tests/rs_test_{2,3,4,5}d.cpp.

    A grid fine enough for the integration is not affordable in 5D. The 5D references are therefore
    estimated from a large number of samples (--reference-samples) drawn by exact samplers, which
    are independent of the tested buffers: linear transform of normal variates, mixture of them,
    inverse of the radial CDF with uniform direction for the shell and sequential normal proposals
    with exact rejection for the Rosenbrock density. Samples outside of the domain are discarded,
    which is the exact truncation. The product distribution has an exact reference in every dimension.
    The same references can be used in lower dimensions with --reference-method samples.

Spherical
    The directions written by tests/spherical_distributions.cpp are converted to the angles (phi, theta)
    and measured as a 2D distribution with the density multiplied by sin(theta).

Input files (written by the test programs to build/data)
    test-<buffer>-<name>-<interval>-<iteration>.data, for example test-rspav-3d-shell-22-1.data

    With --slice only the file of the longest interval is read, as it holds the whole sequence,
    and the sub-intervals are sliced from it at random offsets, which is what the test programs do.

Usage
    measure.py 1d|params|circular|spherical|2d|3d|4d|5d [--data DIR] [--tests] [--csv FILE] ...
"""

import argparse
import hashlib
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import special, stats
from scipy.interpolate import PchipInterpolator

BUFFERS = ["rsdef", "rsadv", "rsbox", "rspav"]
BUFFER_TITLES = {"rsdef": "RS buffer", "rsadv": "Advanced buffer", "rsbox": "Box buffer", "rspav": "Pav buffer"}
INTERVALS = [100, 500, 1000, 1500, 2000, 2500, 5000, 7500, 10000, 12500, 15000, 25000, 50000,
             75000, 100000, 250000, 500000, 750000, 1000000, 1250000, 1500000, 2000000]


# ---------------------------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------------------------

def load_samples(path, dim=1):
    """Fast loader of the text files produced by the tests (one sample per line, comma separated)."""
    with open(path, "rb") as file:
        raw = file.read()
    if dim > 1:
        raw = raw.replace(b",", b" ")
    data = np.array(raw.split(), dtype=np.float64)
    if dim > 1:
        if data.size % dim != 0:
            raise ValueError(f"{path}: number of values is not divisible by {dim}")
        data = data.reshape(-1, dim)
    return data


# ---------------------------------------------------------------------------------------------
# 1D metrics and tests
# ---------------------------------------------------------------------------------------------

def ecdf_sorted(xs):
    """ECDF of sorted samples at the samples themselves, i.e. the fraction of samples <= x (ties share the value)."""
    last = np.flatnonzero(np.concatenate([xs[1:] != xs[:-1], [True]]))
    return np.repeat(last + 1, np.diff(np.concatenate([[-1], last]))) / xs.size


def mape_sorted(reference, ecdf):
    """100 * mean(|CDF - ECDF| / CDF), points with zero reference CDF are left out."""
    mask = reference > 0.0
    return 100.0 * np.mean(np.abs(reference[mask] - ecdf[mask]) / reference[mask])


def mape_1d(samples, cdf):
    """100 * mean(|CDF - ECDF| / CDF) at the sample points."""
    xs = np.sort(samples)
    return mape_sorted(cdf(xs), ecdf_sorted(xs))


def _ad_inf(z):
    """Limiting distribution of the Anderson-Darling statistic, Marsaglia & Marsaglia (2004)."""
    if z < 2.0:
        return (math.exp(-1.2337141 / z) / math.sqrt(z)
                * (2.00012 + (0.247105 - (0.0649821 - (0.0347962 - (0.011672 - 0.00168691 * z) * z) * z) * z) * z))
    return math.exp(-math.exp(1.0776 - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z) * z))


def _ad_errfix(n, x):
    """Finite sample correction of the Anderson-Darling distribution, Marsaglia & Marsaglia (2004)."""
    if x > 0.8:
        return (-130.2137 + (745.2337 - (1705.091 - (1950.646 - (1116.360 - 255.7844 * x) * x) * x) * x) * x) / n
    c = 0.01265 + 0.1757 / n
    if x < c:
        t = x / c
        t = math.sqrt(t) * (1.0 - t) * (49.0 * t - 102.0)
        return t * (0.0037 / n ** 3 + 0.00078 / n ** 2 + 0.00006 / n)
    t = (x - c) / (0.8 - c)
    t = -0.00022633 + (6.54034 - (14.6538 - (14.458 - (8.259 - 1.91864 * t) * t) * t) * t) * t
    return t * (0.04213 + 0.01365 / n) / n


def anderson_darling(u):
    """Anderson-Darling test of uniformity of u = CDF(x), returns (statistic, p-value)."""
    n = u.size
    us = np.clip(np.sort(u), 1e-300, 1.0 - 1e-16)
    i = np.arange(1, n + 1)
    statistic = -n - np.sum((2 * i - 1) * (np.log(us) + np.log1p(-us[::-1]))) / n
    if not np.isfinite(statistic) or statistic <= 0.0:
        return statistic, float("nan")
    x = _ad_inf(statistic)
    return statistic, min(1.0, max(0.0, 1.0 - (x + _ad_errfix(n, x))))


def gof_tests(u):
    """P-values of the three goodness of fit tests for the values u = CDF(x), which should be uniform."""
    u = np.clip(u, 0.0, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cvm = stats.cramervonmises(u, "uniform")
    # the p-value of an extremely large Cramer-von Mises statistic is not representable and comes out as NaN
    cvm_pvalue = cvm.pvalue if np.isfinite(cvm.pvalue) else (0.0 if cvm.statistic > 1.0 else float("nan"))
    return {
        "AD": anderson_darling(u)[1],
        "CVM": cvm_pvalue,
        "KS": stats.kstest(u, "uniform").pvalue,
    }


# ---------------------------------------------------------------------------------------------
# 1D distributions, parameters and domains are the same as in tests/rs_test_1d.cpp,
# tests/rs_test_params.cpp and tests/circular_distributions.cpp
# ---------------------------------------------------------------------------------------------

class Case1D:
    def __init__(self, name, key, cdf, lo, hi):
        self.name = name
        self.key = key
        self.raw_cdf = cdf
        self.lo = lo
        self.hi = hi

    def cdf(self, truncated=True):
        if not truncated:
            return self.raw_cdf
        low = float(self.raw_cdf(np.array([self.lo]))[0])
        high = float(self.raw_cdf(np.array([self.hi]))[0])
        return lambda x: np.clip((self.raw_cdf(x) - low) / (high - low), 0.0, 1.0)


def _sech_cdf(x):
    return 2.0 / math.pi * np.arctan(np.exp(0.5 * math.pi * x))


def _weibull_cdf(scale, shape):
    return lambda x: -np.expm1(-np.power(np.maximum(x, 0.0) / scale, shape))


def _cauchy_cdf(x0, gamma):
    return lambda x: 0.5 + np.arctan((x - x0) / gamma) / math.pi


def _laplace_cdf(mu, b):
    return lambda x: np.where(x < mu, 0.5 * np.exp(np.minimum(x - mu, 0.0) / b), 1.0 - 0.5 * np.exp(-np.maximum(x - mu, 0.0) / b))


def _landau_cdf(x):
    """CDF of the approximation exp(-(x + exp(-x)) / 2) / sqrt(2 pi) used by LandauDistribution (Moyal distribution)."""
    return 2.0 * special.ndtr(-np.exp(-0.5 * x))


def _frechet_cdf(alpha, scale, m):
    def cdf(x):
        t = np.maximum((x - m) / scale, 1e-300)
        return np.exp(-np.power(t, -alpha))

    return cdf


def _wrapped_cauchy_cdf(mu, gamma):
    rho = math.exp(-gamma)

    def base(phi):
        return np.arctan2((1.0 + rho) * np.sin(0.5 * phi), (1.0 - rho) * np.cos(0.5 * phi)) / math.pi

    return lambda x: base(x - mu) - base(np.array(-mu))


def _cardioid_cdf(mu, rho):
    return lambda x: (x + 2.0 * rho * (np.sin(x - mu) + math.sin(mu))) / (2.0 * math.pi)


CASES_1D = {
    "1d": [
        Case1D("Normal", "normal", lambda x: special.ndtr(x), -7, 7),
        Case1D("Exponential", "exponential", lambda x: -np.expm1(-1.5 * np.maximum(x, 0.0)), 0, 7),
        Case1D("Logistic", "logistic", lambda x: special.expit(x - 2.0), -10, 20),
        Case1D("Cauchy", "cauchy", lambda x: 0.5 + np.arctan(x) / math.pi, -100, 100),
        Case1D("Weibull", "weibull", _weibull_cdf(1.0, 5.0), 0.01, 3),
        Case1D("Gumbel", "gumbel", lambda x: np.exp(-np.exp(-(x - 1.5) / 3.0)), -20, 50),
        Case1D("Hyperbolic Secant", "sech", _sech_cdf, -6, 6),
        Case1D("Landau", "landau", _landau_cdf, -3, 15),
        Case1D("Laplace", "laplace", _laplace_cdf(0.0, 1.0), -10, 10),
        Case1D("Rayleigh", "rayleigh", lambda x: -np.expm1(-0.5 * np.square(np.maximum(x, 0.0))), 0, 10),
        Case1D("Frechet", "frechet", _frechet_cdf(2.0, 1.0, 0.0), 0.001, 10),
    ],
    "params": [
        Case1D("Cauchy 1", "cauchy-1", _cauchy_cdf(0.5, 0.5), -100, 100),
        Case1D("Cauchy 2", "cauchy-2", _cauchy_cdf(-2.0, 1.0), -100, 100),
        Case1D("Cauchy 3", "cauchy-3", _cauchy_cdf(1.0, 0.3), -100, 100),
        Case1D("Cauchy 4", "cauchy-4", _cauchy_cdf(0.0, 2.0), -100, 100),
        Case1D("Weibull 1", "weibull-1", _weibull_cdf(1.0, 0.5), 0.01, 3),
        Case1D("Weibull 2", "weibull-2", _weibull_cdf(2.0, 1.0), 0.01, 3),
        Case1D("Weibull 3", "weibull-3", _weibull_cdf(1.0, 1.5), 0.01, 3),
        Case1D("Weibull 4", "weibull-4", _weibull_cdf(1.5, 4.0), 0.01, 3),
    ],
    "circular": [
        Case1D("Von Mises", "vonmises", lambda x: stats.vonmises.cdf(x, 2.0, loc=math.pi), 0, 2 * math.pi),
        Case1D("Wrapped Cauchy", "wrappedcauchy", _wrapped_cauchy_cdf(0.0, 0.25), 0, 2 * math.pi),
        Case1D("Cardioid", "cardioid", _cardioid_cdf(0.0, 0.25), 0, 2 * math.pi),
        Case1D("Wrapped Exponential", "wrappedexp",
               lambda x: -np.expm1(-x) / -math.expm1(-2.0 * math.pi), 0, 2 * math.pi),
    ],
}


# ---------------------------------------------------------------------------------------------
# nD densities, vectorised over points of shape (..., dim)
# ---------------------------------------------------------------------------------------------

def _normal_lobe(mu, si, corr):
    """Multivariate normal density given by mean, standard deviations and correlation matrix."""
    mu = np.asarray(mu, dtype=np.float64)
    si = np.asarray(si, dtype=np.float64)
    corr = np.asarray(corr, dtype=np.float64)
    inverse = np.linalg.inv(corr)
    dim = mu.size
    norm = 1.0 / (math.pow(2.0 * math.pi, 0.5 * dim) * np.prod(si) * math.sqrt(np.linalg.det(corr)))

    def f(x):
        t = (x - mu) / si
        return norm * np.exp(-0.5 * ((t @ inverse) * t).sum(axis=-1))

    return f


def _corr2(ro):
    return [[1.0, ro], [ro, 1.0]]


def _corr3(ro):
    xy, xz, yz = ro
    return [[1.0, xy, xz], [xy, 1.0, yz], [xz, yz, 1.0]]


def _corr4(ro):
    xy, xz, xw, yz, yw, zw = ro
    return [[1.0, xy, xz, xw], [xy, 1.0, yz, yw], [xz, yz, 1.0, zw], [xw, yw, zw, 1.0]]


def _corr5(ro):
    """Correlation coefficients in order (xy, xz, xw, xv, yz, yw, yv, zw, zv, wv)."""
    corr = np.eye(5)
    corr[np.triu_indices(5, 1)] = ro
    return (corr + corr.T - np.eye(5)).tolist()


def _mixture(lobes, weights):
    def f(x):
        value = 0.0
        for lobe, weight in zip(lobes, weights):
            value = value + weight * lobe(x)
        return value

    return f


def _hat(x):
    r2 = x[..., 0] ** 2 + x[..., 1] ** 2
    nominator = (r2 - 1) * (r2 + 1) * (r2 - 2) * (r2 + 2) * (r2 - 3) * (r2 + 3) / 5.0 + 10.0
    return nominator / np.power(r2, r2)


def _segment_distance2(a, b, x):
    """Squared distance of points x to the line segment ab."""
    a = np.asarray(a, dtype=np.float64)
    ab = np.asarray(b, dtype=np.float64) - a
    t = np.clip(np.einsum("...i,i->...", x - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    diff = a + t[..., None] * ab - x
    return np.einsum("...i,...i->...", diff, diff)


def _sd_ellipse(p, ab):
    """Signed distance to an ellipse, port of HurjunDistribution::sdEllipse."""
    px, py = np.abs(p[..., 0]), np.abs(p[..., 1])
    swap = px > py
    px, py = np.where(swap, py, px), np.where(swap, px, py)
    ax, ay = np.where(swap, ab[1], ab[0]), np.where(swap, ab[0], ab[1])

    l = ay * ay - ax * ax
    m = ax * px / l
    m2 = m * m
    n = ay * py / l
    n2 = n * n
    c = (m2 + n2 - 1.0) / 3.0
    c3 = c * c * c
    q = c3 + m2 * n2 * 2.0
    d = c3 + m2 * n2
    g = m + m * n2

    with np.errstate(invalid="ignore", divide="ignore"):
        # d < 0
        h = np.arccos(np.clip(q / c3, -1.0, 1.0)) / 3.0
        s = np.cos(h)
        t = np.sin(h) * math.sqrt(3.0)
        rx = np.sqrt(-c * (s + t + 2.0) + m2)
        ry = np.sqrt(-c * (s - t + 2.0) + m2)
        co_neg = (ry + np.sign(l) * rx + np.abs(g) / (rx * ry) - m) / 2.0
        # d >= 0
        h = 2.0 * m * n * np.sqrt(np.maximum(d, 0.0))
        s = np.cbrt(q + h)
        u = np.cbrt(q - h)
        rx = -s - u - c * 4.0 + 2.0 * m2
        ry = (s - u) * math.sqrt(3.0)
        rm = np.sqrt(rx * rx + ry * ry)
        co_pos = (ry / np.sqrt(rm - rx) + 2.0 * g / rm - m) / 2.0

    co = np.where(d < 0.0, co_neg, co_pos)
    rx = ax * co
    ry = ay * np.sqrt(np.maximum(1.0 - co * co, 0.0))
    return np.hypot(rx - px, ry - py) * np.sign(py - ry)


_HURJUN_SEGMENTS = [((.2, .73), (.8, .73)), ((.5, .73), (.5, .85)), ((.95, .2), (.95, .85)), ((.8, .55), (.95, .55)),
                    ((1.1, .85), (1.6, .85)), ((1.35, .85), (1.15, .6)), ((1.35, .85), (1.55, .6)),
                    ((1.05, .5), (1.65, .5)), ((1.35, .5), (1.35, .35)), ((1.1, .4), (1.1, .2)), ((1.1, .2), (1.6, .2))]


def _hurjun(x):
    d = np.minimum(10.0, np.abs(_sd_ellipse(x - 0.5, (0.2, 0.15))))
    for a, b in _HURJUN_SEGMENTS:
        d = np.minimum(d, np.sqrt(_segment_distance2(a, b, x)))
    inner = np.clip(1.4 - np.power(np.clip(d, 0.0, 1.0), 0.2), 0.0, 1.0)
    return np.clip(np.power(inner, 5.2), 0.0, 1.0)


def _cauchy(mu, gamma):
    mu = np.asarray(mu, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)

    def f(x):
        t = (x - mu) / gamma
        base = 1.0 + np.einsum("...i,...i->...", t, t)
        return 1.0 / (math.pi ** 2 * np.prod(gamma) * base * base)

    return f


def _shell(center, radius, sigma):
    center = np.asarray(center, dtype=np.float64)

    def f(x):
        diff = x - center
        d = (np.sqrt(np.einsum("...i,...i->...", diff, diff)) - radius) / sigma
        return np.exp(-0.5 * d * d)

    return f


def _helix(center, radius, pitch, turns, sigma, segments_per_turn=32):
    center = np.asarray(center, dtype=np.float64)
    segments = max(1, math.ceil(turns * segments_per_turn))
    t = np.arange(segments + 1) / segments
    angle = 2.0 * math.pi * turns * t
    points = center + np.stack([radius * np.cos(angle), radius * np.sin(angle), pitch * turns * (t - 0.5)], axis=1)

    def f(x):
        d2 = np.full(x.shape[:-1], np.inf)
        for i in range(segments):
            d2 = np.minimum(d2, _segment_distance2(points[i], points[i + 1], x))
        return np.exp(-0.5 * d2 / (sigma * sigma))

    return f


def _rosenbrock(b, scale):
    def f(x):
        total = 0.0
        for i in range(x.shape[-1] - 1):
            total = total + (1.0 - x[..., i]) ** 2 + b * (x[..., i + 1] - x[..., i] ** 2) ** 2
        return np.exp(-total / scale)

    return f


def _dirichlet(alpha):
    alpha = np.asarray(alpha, dtype=np.float64)
    log_norm = special.gammaln(alpha.sum()) - special.gammaln(alpha).sum()

    def f(x):
        w = 1.0 - x.sum(axis=-1)
        inside = np.all(x > 0.0, axis=-1) & (w > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            exponent = log_norm + ((alpha[:-1] - 1.0) * np.log(x)).sum(axis=-1) + (alpha[-1] - 1.0) * np.log(w)
        return np.where(inside, np.exp(exponent), 0.0)

    return f


def _product(marginals):
    def f(x):
        value = 1.0
        for i, marginal in enumerate(marginals):
            value = value * marginal(x[..., i])
        return value

    return f


def _gumbel_pdf(mu, beta):
    def f(x):
        z = (x - mu) / beta
        return np.exp(-(z + np.exp(-z))) / beta

    return f


def _laplace_pdf(mu, b):
    return lambda x: np.exp(-np.abs(x - mu) / b) / (2.0 * b)


def _weibull_pdf(scale, shape):
    def f(x):
        xp = np.maximum(x, 0.0) / scale
        with np.errstate(invalid="ignore", divide="ignore"):
            value = shape / scale * np.power(xp, shape - 1.0) * np.exp(-np.power(xp, shape))
        return np.where(x < 0.0, 0.0, value)

    return f


def _cauchy_pdf(x0, gamma):
    return lambda x: 1.0 / (math.pi * gamma * (1.0 + ((x - x0) / gamma) ** 2))


def _logistic_pdf(mu, scale):
    def f(x):
        e = np.exp(-np.abs(x - mu) / scale)
        return e / (scale * (1.0 + e) ** 2)

    return f


# ---------------------------------------------------------------------------------------------
# exact samplers of the nD densities, used by the references estimated from samples.
# A sampler is called as sampler(rng, n, lo, hi) and returns an array of samples of the density
# which is not truncated to the domain, the samples outside of the domain are discarded by the caller.
# ---------------------------------------------------------------------------------------------

def _sample_normal(mu, si, corr):
    mu = np.asarray(mu, dtype=np.float64)
    # x = mu + A z has the covariance A A^T
    transform = (np.asarray(si, dtype=np.float64)[:, None] * np.linalg.cholesky(np.asarray(corr, dtype=np.float64))).T

    def sample(rng, n, lo, hi):
        return rng.standard_normal((n, mu.size)) @ transform + mu

    return sample


def _sample_mixture(samplers, weights):
    weights = np.asarray(weights, dtype=np.float64) / np.sum(weights)

    def sample(rng, n, lo, hi):
        # the lobes are truncated together, a lobe which is cut more by the domain thus loses more samples,
        # which is the behaviour of the truncated mixture density
        counts = rng.multinomial(n, weights)
        parts = [sampler(rng, count, lo, hi) for sampler, count in zip(samplers, counts) if count > 0]
        return rng.permutation(np.concatenate(parts, axis=0))

    return sample


def _sample_shell(center, radius, sigma):
    """Density exp(-(|x - c| - R)^2 / (2 sigma^2)): uniform direction, the radius has the density r^(d - 1) times the falloff."""
    center = np.asarray(center, dtype=np.float64)
    dim = center.size
    # radial CDF tabulated far into the tails (beyond them the density is below 1e-30 of its maximum)
    r = np.linspace(max(0.0, radius - 12.0 * sigma), radius + 12.0 * sigma, 400001)
    density = np.power(r, dim - 1) * np.exp(-0.5 * ((r - radius) / sigma) ** 2)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
    cdf /= cdf[-1]

    def sample(rng, n, lo, hi):
        direction = rng.standard_normal((n, dim))
        direction /= np.sqrt(np.einsum("ij,ij->i", direction, direction))[:, None]
        return center + direction * np.interp(rng.random(n), cdf, r)[:, None]

    return sample


def _sample_rosenbrock(b, scale):
    """
    Density exp(-sum_i [(1 - x_i)^2 + b (x_{i+1} - x_i^2)^2] / scale), i = 0 .. d - 2.
    Proposal: x_0 ~ N(1, scale / 2) and x_{i+1} ~ N(x_i^2, scale / (2 b)), it covers the terms (1 - x_0)^2 and
    b (x_{i+1} - x_i^2)^2 exactly. The ratio of the density and the proposal is the product of the remaining
    terms exp(-(1 - x_i)^2 / scale), i = 1 .. d - 2, which is at most 1 and it is the probability of the acceptance.
    """
    sd_first = math.sqrt(0.5 * scale)
    sd_next = math.sqrt(0.5 * scale / b)

    def sample(rng, n, lo, hi):
        dim = lo.size
        x = np.empty((n, dim))
        # the first coordinate is drawn from the normal distribution truncated to the domain, the rest
        # of the proposal does not depend on the truncation, so this only saves the proposals discarded later
        low, high = special.ndtr((lo[0] - 1.0) / sd_first), special.ndtr((hi[0] - 1.0) / sd_first)
        x[:, 0] = 1.0 + sd_first * special.ndtri(low + (high - low) * rng.random(n))
        log_accept = np.zeros(n)
        for i in range(1, dim):
            x[:, i] = x[:, i - 1] ** 2 + sd_next * rng.standard_normal(n)
            if i < dim - 1:
                log_accept -= (1.0 - x[:, i]) ** 2 / scale
        return x[np.log(rng.random(n)) < log_accept]

    return sample


class CaseND:
    """
    name, key       printed name and the name used in the data file
    lo, hi          domain
    density         vectorised (unnormalised) density
    exact_marginals optional exact marginal CDFs, they are used instead of the numerical ones
    independent     True if the density is a product of its marginals, the exact marginals then give
                    also the exact joint CDF
    sampler         optional exact sampler of the density, see the samplers above
    axes            names of the axes (default: x, y, z, w, v)
    columns         number of the columns of the data files, if it differs from the dimension
    transform       optional mapping of the rows of the data files into the domain of the density
    """

    def __init__(self, name, key, lo, hi, density, exact_marginals=None, independent=False, sampler=None,
                 axes=None, columns=None, transform=None):
        self.sampler = sampler
        self.axes = axes or "xyzwv"
        self.columns = columns
        self.transform = transform
        self.name = name
        self.key = key
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.dim = self.lo.size
        self.density = density
        self.exact_marginals = exact_marginals
        self.independent = independent and exact_marginals is not None


def load_case_samples(case, path):
    """Samples of a data file in the domain of the density of the case."""
    samples = load_samples(path, case.columns or case.dim)
    return case.transform(samples) if case.transform else samples


def _truncated(cdf, lo, hi):
    low, high = float(cdf(np.array([lo]))[0]), float(cdf(np.array([hi]))[0])
    return lambda x: (cdf(x) - low) / (high - low)


def _box(dim, lo, hi):
    return [lo] * dim, [hi] * dim


_RO4 = (0.5, -0.3, 0.2, 0.1, 0.4, -0.2)
_RO5 = (0.5, -0.3, 0.2, 0.1, 0.1, 0.4, 0.0, -0.2, -0.1, 0.2)


def _normal_case(name, key, lo, hi, mu, si, corr):
    return CaseND(name, key, lo, hi, _normal_lobe(mu, si, corr), sampler=_sample_normal(mu, si, corr))


def _mixture_case(name, key, lo, hi, lobes, weights, corr):
    """lobes: [(mu, si, ro)], corr: function which makes the correlation matrix of ro."""
    return CaseND(name, key, lo, hi,
                  _mixture([_normal_lobe(mu, si, corr(ro)) for mu, si, ro in lobes], weights),
                  sampler=_sample_mixture([_sample_normal(mu, si, corr(ro)) for mu, si, ro in lobes], weights))


def _logistic_cdf(mu, scale):
    return lambda x: special.expit((x - mu) / scale)


_PRODUCT_DOMAIN = ([-3.0, -5.0, 0.0, -6.0], [8.0, 5.0, 4.0, 6.0])
_PRODUCT_CDFS = [
    _truncated(lambda x: np.exp(-np.exp(-x)), -3.0, 8.0),
    _truncated(lambda x: np.where(x < 0.5, 0.5 * np.exp((x - 0.5) / 0.7), 1.0 - 0.5 * np.exp(-(x - 0.5) / 0.7)), -5.0, 5.0),
    _truncated(_weibull_cdf(1.0, 1.5), 0.0, 4.0),
    _truncated(lambda x: 0.5 + np.arctan(x / 0.5) / math.pi, -6.0, 6.0),
]
_PRODUCT_PDFS = [_gumbel_pdf(0.0, 1.0), _laplace_pdf(0.5, 0.7), _weibull_pdf(1.0, 1.5), _cauchy_pdf(0.0, 0.5)]

# the 5D product adds the logistic marginal
_PRODUCT5_DOMAIN = (_PRODUCT_DOMAIN[0] + [-8.0], _PRODUCT_DOMAIN[1] + [8.0])
_PRODUCT5_CDFS = _PRODUCT_CDFS + [_truncated(_logistic_cdf(0.0, 1.0), -8.0, 8.0)]
_PRODUCT5_PDFS = _PRODUCT_PDFS + [_logistic_pdf(0.0, 1.0)]

def _direction_to_angles(samples):
    """Unit directions (x, y, z) to the angles (phi, theta), the same convention as GridSpherical uses."""
    x, y, z = samples[:, 0], samples[:, 1], samples[:, 2]
    phi = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    # atan2 keeps the precision near the poles, where acos(z) loses it
    theta = np.arctan2(np.hypot(x, y), z)
    return np.stack([phi, theta], axis=1)


def _spherical_gaussian(k, mean):
    """Spherical Gaussian exp(k * dot(d, mean)) as a density of the angles (phi, theta), i.e. times sin(theta)."""
    mean = np.asarray(mean, dtype=np.float64)
    mean = mean / np.linalg.norm(mean)

    def f(x):
        phi, theta = x[..., 0], x[..., 1]
        sin_theta = np.sin(theta)
        dot = sin_theta * (np.cos(phi) * mean[0] + np.sin(phi) * mean[1]) + np.cos(theta) * mean[2]
        return np.exp(k * (dot - 1.0)) * np.maximum(sin_theta, 0.0)

    return f


def _spherical_case(name, key, density, **kwargs):
    return CaseND(name, key, [0.0, 0.0], [2.0 * math.pi, math.pi], density, axes=("phi", "theta"), columns=3,
                  transform=_direction_to_angles, **kwargs)


CASES_ND = {
    # tests/spherical_distributions.cpp, the directions are measured in the angles (phi, theta)
    "spherical": [
        # around the pole the angles are independent: phi is uniform and theta has a closed form CDF
        _spherical_case("Spherical Gaussian", "spherical-gaussian", _spherical_gaussian(6.0, [0, 0, 1]),
                        exact_marginals=[lambda x: np.clip(x / (2.0 * math.pi), 0.0, 1.0),
                                         lambda x: np.expm1(-6.0 * (1.0 - np.cos(np.clip(x, 0.0, math.pi))))
                                         / math.expm1(-12.0)],
                        independent=True),
        _spherical_case("Spherical Gaussian (tilted)", "spherical-gaussian-tilted",
                        _spherical_gaussian(20.0, [1, 1, 1])),
    ],
    # tests/rs_test_2d.cpp
    "2d": [
        CaseND("Bivariate Normal", "2d-bivariatenormal", *_box(2, -15, 15), _normal_lobe([0, 0], [1, 1], _corr2(0.5)),
               exact_marginals=[_truncated(special.ndtr, -15, 15)] * 2),
        CaseND("Hat", "2d-hat", *_box(2, -3, 3), _hat),
        CaseND("Hurjun", "2d-hurjun", [0, 0], [2, 1], _hurjun),
        CaseND("Gaussian Mixture", "2d-gmm", *_box(2, -5, 5), _mixture(
            [_normal_lobe(mu, si, _corr2(ro)) for mu, si, ro in [
                ([0, 0], [1.5, 1.5], 0.0), ([-3, -3], [0.5, 0.5], 0.1), ([0.5, 2.0], [1, 0.5], -0.5),
                ([-1, -3], [1, 0.95], 0.3), ([3, 0], [1, 1], 0.6)]],
            [0.45, 0.2, 0.2, 0.05, 0.1])),
    ],
    # tests/rs_test_3d.cpp
    "3d": [
        CaseND("Trivariate Normal", "3d-trivariatenormal", *_box(3, -4, 4),
               _normal_lobe([0.3, -0.2, 0.5], [1.0, 0.5, 0.8], _corr3((0.6, -0.3, 0.2)))),
        CaseND("Gaussian Mixture", "3d-gmm", *_box(3, -5, 5), _mixture(
            [_normal_lobe(mu, si, _corr3(ro)) for mu, si, ro in [
                ([0, 0, 0], [1.0, 1.0, 1.0], (0.0, 0.0, 0.0)), ([-2, -2, 1], [0.5, 0.5, 0.5], (0.1, 0.0, 0.0)),
                ([0.5, 2.0, -1.5], [1.0, 0.5, 0.7], (-0.5, 0.2, 0.1)), ([2, -1, 2], [0.6, 0.9, 0.4], (0.3, -0.4, 0.2))]],
            [0.4, 0.2, 0.25, 0.15])),
        CaseND("Trivariate Cauchy", "3d-cauchy", *_box(3, -10, 10), _cauchy([0.5, 0.0, -0.5], [0.5, 1.0, 0.7])),
        CaseND("Spherical Shell", "3d-shell", *_box(3, -3, 3), _shell([0, 0, 0], 2.0, 0.1)),
        CaseND("Helix", "3d-helix", [-3, -3, -4], [3, 3, 4], _helix([0, 0, 0], 2.0, 2.0, 3.0, 0.1)),
        CaseND("Rosenbrock", "3d-rosenbrock", [-2, -1, -1], [2, 3, 5], _rosenbrock(100.0, 20.0)),
        CaseND("Dirichlet", "3d-dirichlet", *_box(3, 0, 1), _dirichlet([2.0, 3.0, 4.0, 5.0]),
               exact_marginals=[lambda x, a=a: special.betainc(a, 14.0 - a, np.clip(x, 0.0, 1.0)) for a in (2.0, 3.0, 4.0)]),
    ],
    # tests/rs_test_4d.cpp
    "4d": [
        _normal_case("Normal", "4d-normal", *_box(4, -4, 4), [0.3, -0.2, 0.5, 0.0], [1.0, 0.6, 0.8, 0.7], _corr4(_RO4)),
        _mixture_case("Gaussian Mixture", "4d-gmm", *_box(4, -5, 5), [
            ([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ([-2, -2, 1, 2], [0.5, 0.5, 0.5, 0.5], (0.1, 0.0, 0.0, 0.0, 0.2, 0.0)),
            ([0.5, 2.0, -1.5, -1.0], [1.0, 0.5, 0.7, 0.8], (-0.5, 0.2, 0.1, 0.0, 0.3, -0.2)),
            ([2, -1, 2, -2], [0.6, 0.9, 0.5, 0.7], (0.3, -0.4, 0.2, 0.1, 0.0, 0.2))],
            [0.4, 0.2, 0.25, 0.15], _corr4),
        CaseND("Product of 1D", "4d-product", *_PRODUCT_DOMAIN, _product(_PRODUCT_PDFS),
               exact_marginals=_PRODUCT_CDFS, independent=True),
        CaseND("Rosenbrock", "4d-rosenbrock", [-2, -1, -1, -1], [2, 3, 5, 9], _rosenbrock(100.0, 20.0),
               sampler=_sample_rosenbrock(100.0, 20.0)),
        CaseND("Spherical Shell", "4d-shell", *_box(4, -3, 3), _shell([0, 0, 0, 0], 2.0, 0.1),
               sampler=_sample_shell([0, 0, 0, 0], 2.0, 0.1)),
    ],
    # tests/rs_test_5d.cpp
    "5d": [
        _normal_case("Normal", "5d-normal", *_box(5, -4, 4), [0.3, -0.2, 0.5, 0.0, -0.4], [1.0, 0.6, 0.8, 0.7, 0.9],
                     _corr5(_RO5)),
        _mixture_case("Gaussian Mixture", "5d-gmm", *_box(5, -5, 5), [
            ([0, 0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0, 1.0], (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ([-2, -2, 1, 2, -1], [0.5, 0.5, 0.5, 0.5, 0.5], (0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.1)),
            ([0.5, 2.0, -1.5, -1.0, 2.0], [1.0, 0.5, 0.7, 0.8, 0.6], (-0.5, 0.2, 0.1, 0.0, 0.0, 0.3, 0.1, -0.2, 0.0, 0.2)),
            ([2, -1, 2, -2, 1], [0.6, 0.9, 0.5, 0.7, 0.8], (0.3, -0.4, 0.2, 0.0, 0.1, 0.0, -0.2, 0.2, 0.0, 0.1))],
            [0.4, 0.2, 0.25, 0.15], _corr5),
        CaseND("Product of 1D", "5d-product", *_PRODUCT5_DOMAIN, _product(_PRODUCT5_PDFS),
               exact_marginals=_PRODUCT5_CDFS, independent=True),
        CaseND("Rosenbrock", "5d-rosenbrock", [-2, -1, -1, -1, -1], [2, 3, 4, 5, 8], _rosenbrock(100.0, 20.0),
               sampler=_sample_rosenbrock(100.0, 20.0)),
        CaseND("Spherical Shell", "5d-shell", *_box(5, -3, 3), _shell([0, 0, 0, 0, 0], 2.0, 0.1),
               sampler=_sample_shell([0, 0, 0, 0, 0], 2.0, 0.1)),
    ],
}

# default resolutions per axis: reference integration grid and the lattice of the joint CDF
DEFAULT_REFERENCE = {2: 2048, 3: 256, 4: 128}
DEFAULT_LATTICE = {2: 256, 3: 64, 4: 32, 5: 16}
# references estimated from samples: number of samples and number of the bins of the marginal CDFs
DEFAULT_REFERENCE_SAMPLES = 400_000_000
REFERENCE_BINS = 4096


# ---------------------------------------------------------------------------------------------
# nD reference
# ---------------------------------------------------------------------------------------------

def _second_difference(values, axis):
    """Second difference along an axis, one-sided in the boundary cells."""
    second = np.diff(values, n=2, axis=axis)
    return np.concatenate([np.take(second, [0], axis=axis), second, np.take(second, [-1], axis=axis)], axis=axis)


def integrate(case, resolution, lattice, max_points=1 << 21):
    """
    Integrates the density over the cells of a regular grid with given resolution per axis.
    Returns the masses summed to the lattice cells, the marginal masses of the fine cells
    for every axis and the total mass.

    The midpoint value is corrected by the second differences along every axis,
    integral over a cell = h * (f_i + (f_{i-1} - 2 f_i + f_{i+1}) / 24) + O(h^5),
    which makes also the partial (cumulative) sums fourth order accurate for smooth densities.

    The grid is processed in slabs along the first axis, the memory thus does not depend
    on the resolution of the first axis.
    """
    dim = case.dim
    factor = resolution // lattice
    step = (case.hi - case.lo) / resolution
    axes = [case.lo[k] + (np.arange(resolution) + 0.5) * step[k] for k in range(dim)]
    layer_points = resolution ** (dim - 1)
    # slabs consist of whole lattice cells
    thickness = factor * max(1, max_points // layer_points // factor)
    layers_per_call = max(1, max_points // layer_points)

    def evaluate(start):
        stop = min(resolution, start + thickness)
        raw = np.empty((stop - start,) + (resolution,) * (dim - 1), dtype=np.float64)
        for first in range(start, stop, layers_per_call):
            last = min(stop, first + layers_per_call)
            grids = np.meshgrid(axes[0][first:last], *axes[1:], indexing="ij")
            raw[first - start:last - start] = case.density(np.stack(grids, axis=-1))
        return raw

    coarse = np.zeros((lattice,) * dim, dtype=np.float64)
    marginals = [np.zeros(resolution, dtype=np.float64) for _ in range(dim)]
    block_shape = []
    for _ in range(dim - 1):
        block_shape += [lattice, factor]

    starts = list(range(0, resolution, thickness))
    previous_layer = None
    current = evaluate(0)
    for position, start in enumerate(starts):
        following = evaluate(starts[position + 1]) if position + 1 < len(starts) else None

        # second difference along the first axis needs the neighbouring layers
        parts = [current]
        if previous_layer is not None:
            parts.insert(0, previous_layer)
        if following is not None:
            parts.append(following[:1])
        second = np.diff(np.concatenate(parts, axis=0), n=2, axis=0)
        if previous_layer is None:
            second = np.concatenate([second[:1], second], axis=0)
        if following is None:
            second = np.concatenate([second, second[-1:]], axis=0)

        correction = second
        for axis in range(1, dim):
            correction = correction + _second_difference(current, axis)
        masses = (current + correction / 24.0) * np.prod(step)

        stop = start + current.shape[0]
        marginals[0][start:stop] = masses.sum(axis=tuple(range(1, dim)))
        for axis in range(1, dim):
            marginals[axis] += masses.sum(axis=tuple(k for k in range(dim) if k != axis))
        blocks = masses.reshape([current.shape[0] // factor, factor] + block_shape)
        coarse[start // factor:stop // factor] = blocks.sum(axis=tuple(range(1, 2 * dim, 2)))

        previous_layer = current[-1:]
        current = following

    return coarse, marginals, float(coarse.sum())


def cumulate(values):
    """Joint CDF at the upper corners of the lattice cells, i.e. the cumulative sum along every axis."""
    values = np.array(values, dtype=np.float64)
    for axis in range(values.ndim):
        # whole slices are accumulated at once, it is much faster than np.cumsum along a strided axis
        moved = np.moveaxis(values, axis, 0)
        for i in range(1, moved.shape[0]):
            moved[i] += moved[i - 1]
    return values


def sample_reference(case, lattice, total, seed=20231127, bins=REFERENCE_BINS, chunk=1 << 21):
    """
    Estimates the masses of the lattice cells and of the marginal bins from samples of the exact sampler
    of the case. The samples are split into two halves, the difference of the halves estimates the error.
    Returns the same dictionary as Reference._integrate.
    """
    dim = case.dim
    rng = np.random.default_rng(seed)
    extent = case.hi - case.lo
    cells = [np.zeros(lattice ** dim, dtype=np.int64) for _ in range(2)]
    marginals = [np.zeros((dim, bins), dtype=np.int64) for _ in range(2)]

    accepted = 0
    generated = 0
    half = 0
    while accepted < total:
        x = case.sampler(rng, chunk, case.lo, case.hi)
        generated += chunk
        x = x[np.all((x >= case.lo) & (x < case.hi), axis=1)]
        if generated >= 50 * chunk and accepted == 0:
            raise RuntimeError(f"{case.key}: the sampler produces no samples inside of the domain")
        x = x[:total - accepted]
        if x.shape[0] == 0:
            continue

        scaled = (x - case.lo) / extent
        index = np.minimum((scaled * lattice).astype(np.int64), lattice - 1)
        flat = index[:, 0]
        for axis in range(1, dim):
            flat = flat * lattice + index[:, axis]
        cells[half] += np.bincount(flat, minlength=lattice ** dim)
        fine = np.minimum((scaled * bins).astype(np.int64), bins - 1)
        for axis in range(dim):
            marginals[half][axis] += np.bincount(fine[:, axis], minlength=bins)

        accepted += x.shape[0]
        half = 1 - half

    shape = (lattice,) * dim

    def tables(counts):
        table = np.concatenate([np.zeros((dim, 1)), np.cumsum(counts, axis=1)], axis=1).astype(np.float64)
        return table / table[:, -1:]

    cell_probability = (cells[0] + cells[1]).reshape(shape) / float(accepted)
    marginal_tables = tables(marginals[0] + marginals[1])

    # the halves are independent, the difference of their CDFs is about twice the error of the whole estimate
    joint_cdf = cumulate(cell_probability)
    halves = [cumulate(c.reshape(shape) / float(c.sum())) for c in cells]
    mask = cell_probability > 0.0
    joint_error = 100.0 * np.sum(cell_probability[mask] * np.abs(halves[0][mask] - halves[1][mask]) / joint_cdf[mask])
    marginal_error = float(np.max(np.abs(tables(marginals[0]) - tables(marginals[1]))))

    return {"normalisation": float(accepted) / float(generated), "cell_probability": cell_probability,
            "marginal_tables": marginal_tables, "joint_error": joint_error, "marginal_error": marginal_error}


class Reference:
    """
    Reference of a nD distribution, which is either integrated numerically on a regular grid (method "grid"),
    or estimated from samples of an exact sampler (method "samples"). Distributions with independent exact
    marginals need neither of them.
    """

    def __init__(self, case, resolution, lattice, cache_dir=None, method="grid", samples=DEFAULT_REFERENCE_SAMPLES):
        if method == "samples" and case.sampler is None and not case.independent:
            raise ValueError(f"{case.key}: no exact sampler, the reference cannot be estimated from samples")
        if method == "grid" and (resolution % lattice != 0 or (resolution // lattice) % 2 != 0):
            raise ValueError("the reference resolution must be an even multiple of the lattice resolution")

        self.case = case
        self.lattice = lattice
        self.method = "exact" if (method == "samples" and case.independent) else method
        dim = case.dim

        # the integration may take minutes in 4D, the result is thus stored, the file name includes
        # a fingerprint of the density so that a change of its parameters invalidates the stored result
        cache = None
        if cache_dir is not None:
            points = case.lo + np.random.default_rng(12345).random((64, dim)) * (case.hi - case.lo)
            fingerprint = hashlib.sha1(np.concatenate([case.lo, case.hi, case.density(points)]).tobytes()).hexdigest()[:16]
            size = f"s{samples}" if method == "samples" else f"{resolution}"
            cache = os.path.join(cache_dir, f"{case.key}-{size}-{lattice}-{fingerprint}.npz")

        if self.method == "exact":
            # everything is given by the exact marginals, see below
            cache = None
            stored = {"normalisation": 1.0, "joint_error": 0.0, "marginal_error": 0.0,
                      "cell_probability": np.zeros((lattice,) * dim), "marginal_tables": None}
            self.cached = False
        elif cache is not None and os.path.exists(cache):
            stored = np.load(cache)
            self.cached = True
        else:
            stored = sample_reference(case, lattice, samples) if method == "samples" else self._integrate(case, resolution, lattice)
            self.cached = False
            if cache is not None:
                os.makedirs(cache_dir, exist_ok=True)
                temporary = f"{cache}.{os.getpid()}.tmp.npz"
                np.savez(temporary, **stored)
                os.replace(temporary, cache)

        self.normalisation = float(stored["normalisation"])
        self.joint_error = float(stored["joint_error"])
        self.marginal_error = float(stored["marginal_error"])
        self.cell_probability = stored["cell_probability"]
        self.joint_cdf = cumulate(self.cell_probability)

        # marginal CDFs at the edges of the fine grid, interpolated by a monotone cubic
        self.marginal_cdfs = []
        for axis in range(dim if self.method != "exact" else 0):
            table = np.maximum.accumulate(stored["marginal_tables"][axis])
            edges = np.linspace(case.lo[axis], case.hi[axis], table.size)
            self.marginal_cdfs.append(PchipInterpolator(edges, table, extrapolate=False))

        # comparison with the exact marginals, if they are known
        self.exact_error = None
        if case.exact_marginals is not None and self.method != "exact":
            self.exact_error = 0.0
            for axis in range(dim):
                x = np.linspace(case.lo[axis], case.hi[axis], 20001)
                numerical = np.clip(np.nan_to_num(self.marginal_cdfs[axis](x), nan=0.0), 0.0, 1.0)
                difference = np.abs(numerical - case.exact_marginals[axis](x))
                self.exact_error = max(self.exact_error, float(np.max(difference)))

        # exact joint CDF of independent marginals
        self.exact_joint = case.independent
        if case.independent:
            probability = np.ones(())
            for axis in range(dim):
                edges = np.linspace(case.lo[axis], case.hi[axis], lattice + 1)
                probability = np.multiply.outer(probability, np.diff(case.exact_marginals[axis](edges)))
            self.cell_probability = probability / probability.sum()
            self.joint_cdf = cumulate(self.cell_probability)

        self.cell_probability = np.maximum(self.cell_probability, 0.0)

    @staticmethod
    def _integrate(case, resolution, lattice):
        dim = case.dim
        coarse, marginals, total = integrate(case, resolution, lattice)
        cell_probability = coarse / total
        joint_cdf = cumulate(cell_probability)

        marginal_tables = []
        for axis in range(dim):
            table = np.concatenate([[0.0], np.cumsum(marginals[axis])])
            marginal_tables.append(table / table[-1])

        # error estimate: the difference from the same quantities integrated with half of the resolution,
        # it is an upper bound, the error of the finer grid is several times lower
        half_coarse, half_marginals, half_total = integrate(case, resolution // 2, lattice)
        half_cdf = cumulate(half_coarse / half_total)
        mask = cell_probability > 0.0
        joint_error = 100.0 * np.sum(cell_probability[mask] * np.abs(joint_cdf[mask] - half_cdf[mask]) / joint_cdf[mask])
        marginal_error = 0.0
        for axis in range(dim):
            table = np.concatenate([[0.0], np.cumsum(half_marginals[axis])])
            table /= table[-1]
            marginal_error = max(marginal_error, float(np.max(np.abs(table - marginal_tables[axis][::2]))))

        return {"normalisation": total, "cell_probability": cell_probability, "marginal_tables": np.array(marginal_tables),
                "joint_error": joint_error, "marginal_error": marginal_error}

    def marginal(self, axis, x):
        if self.case.exact_marginals is not None:
            return np.clip(self.case.exact_marginals[axis](x), 0.0, 1.0)
        return np.clip(np.nan_to_num(self.marginal_cdfs[axis](x), nan=0.0), 0.0, 1.0)

    def cell_index(self, samples):
        """Flat lattice cell index of every sample."""
        case = self.case
        scaled = (samples - case.lo) / (case.hi - case.lo) * self.lattice
        index = np.clip(scaled.astype(np.int64), 0, self.lattice - 1)
        flat = index[:, 0]
        for axis in range(1, case.dim):
            flat = flat * self.lattice + index[:, axis]
        return flat

    def joint_mape(self, cell_index):
        """Probability weighted MAPE of the joint CDF at the lattice corners."""
        counts = np.bincount(cell_index, minlength=self.lattice ** self.case.dim)
        ecdf = cumulate(counts.reshape((self.lattice,) * self.case.dim).astype(np.float64)) / cell_index.size
        mask = self.cell_probability > 0.0
        return 100.0 * np.sum(self.cell_probability[mask] * np.abs(self.joint_cdf[mask] - ecdf[mask])
                              / self.joint_cdf[mask])


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------

def _summarise(pvalues):
    """Average, minimum and maximum of the p-values per test."""
    return {test: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for test, v in pvalues.items() if len(v)}


def _longest_file(pattern):
    """The file of the longest interval, which holds the whole sequence, or None."""
    for index in range(len(INTERVALS), 0, -1):
        if os.path.exists(pattern.format(index, 1)):
            return pattern.format(index, 1)
    return None


def _slices(total, interval, iterations, rng):
    """Random contiguous sub-intervals, the same scheme as in the test programs."""
    max_offset = total - interval
    return [int(rng.random() * max_offset) if max_offset > 0 else 0 for _ in range(iterations)]


def measure_1d(case, options):
    """Returns {buffer: {"MAPE": [(interval index, samples, value)], "tests": {...}}}."""
    cdf = case.cdf(truncated=not options.untruncated)
    result = {}
    rng = np.random.default_rng(options.seed)

    for buffer in options.buffers:
        pattern = os.path.join(options.data, f"test-{buffer}-{case.key}-{{}}-{{}}.data")
        full = None
        intervals = list(enumerate(INTERVALS, start=1))
        if options.slice:
            source = _longest_file(pattern)
            if source is None:
                continue
            full = load_samples(source)
            intervals = [(i, n) for i, n in intervals if n <= full.size]

        mape = []
        pvalues = {"AD": [], "CVM": [], "KS": []}
        for index, interval in intervals:
            values = []
            if full is not None:
                chunks = [full[o:o + interval] for o in _slices(full.size, interval, options.iterations, rng)]
            else:
                paths = [pattern.format(index, j) for j in range(1, options.iterations + 1)]
                chunks = [load_samples(path) for path in paths if os.path.exists(path)]
            for j, chunk in enumerate(chunks):
                values.append(mape_1d(chunk, cdf))
                if options.tests and j < options.test_iterations:
                    for test, pvalue in gof_tests(cdf(chunk)).items():
                        pvalues[test].append(pvalue)
            if values:
                mape.append((index, interval, float(np.mean(values))))

        if mape:
            result[buffer] = {"MAPE": mape, "tests": _summarise(pvalues)}
    return case.name, result, None


def measure_nd(case, options):
    """Returns {buffer: {metric: [(interval index, samples, value)], "tests": {...}}}."""
    lattice = options.lattice or DEFAULT_LATTICE[case.dim]
    cache_dir = None if options.no_cache else os.path.join(options.data, ".reference-cache")
    method = options.reference_method or ("samples" if case.dim not in DEFAULT_REFERENCE else "grid")
    resolution = options.reference or DEFAULT_REFERENCE.get(case.dim, 0)
    reference = Reference(case, resolution, lattice, cache_dir, method, options.reference_samples)
    info = {"method": reference.method, "samples": options.reference_samples,
            "resolution": resolution, "lattice": lattice, "joint_error": reference.joint_error,
            "marginal_error": reference.marginal_error, "exact_error": reference.exact_error,
            "exact_joint": reference.exact_joint, "exact_marginals": case.exact_marginals is not None,
            "cached": reference.cached}

    result = {}
    rng = np.random.default_rng(options.seed)
    axis_names = case.axes

    for buffer in options.buffers:
        pattern = os.path.join(options.data, f"test-{buffer}-{case.key}-{{}}-{{}}.data")
        intervals = list(enumerate(INTERVALS, start=1))

        # --slice: the longest file holds the whole sequence, the sub-intervals are sliced from it
        cell_index = None
        if options.slice:
            source = _longest_file(pattern)
            if source is None:
                continue
            samples = load_case_samples(case, source)
            total = samples.shape[0]
            cell_index = reference.cell_index(samples)
            marginal_u = [reference.marginal(axis, samples[:, axis]) for axis in range(case.dim)]
            intervals = [(i, n) for i, n in intervals if n <= total]
            del samples

        metrics = {"joint": []}
        for axis in range(case.dim):
            metrics[f"marginal {axis_names[axis]}"] = []
        metrics["marginal mean"] = []
        pvalues = {f"{test} {axis_names[axis]}": [] for test in ("AD", "CVM", "KS") for axis in range(case.dim)}
        for test in ("AD", "CVM", "KS"):
            pvalues[f"{test} min (Bonferroni)"] = []

        for index, interval in intervals:
            # every chunk is the lattice cell index and the marginal CDF values of the samples of one iteration
            chunks = []
            if cell_index is not None:
                for offset in _slices(total, interval, options.iterations, rng):
                    window = slice(offset, offset + interval)
                    chunks.append((cell_index[window], [u[window] for u in marginal_u]))
            else:
                for j in range(1, options.iterations + 1):
                    path = pattern.format(index, j)
                    if os.path.exists(path):
                        samples = load_case_samples(case, path)
                        chunks.append((reference.cell_index(samples),
                                       [reference.marginal(axis, samples[:, axis]) for axis in range(case.dim)]))
            if not chunks:
                continue

            joint = []
            marginal = [[] for _ in range(case.dim)]
            for j, (cells, values) in enumerate(chunks):
                joint.append(reference.joint_mape(cells))
                smallest = {"AD": 1.0, "CVM": 1.0, "KS": 1.0}
                for axis in range(case.dim):
                    u = values[axis]
                    us = np.sort(u)
                    marginal[axis].append(mape_sorted(us, ecdf_sorted(us)))
                    if options.tests and j < options.test_iterations:
                        for test, pvalue in gof_tests(u).items():
                            pvalues[f"{test} {axis_names[axis]}"].append(pvalue)
                            smallest[test] = min(smallest[test], pvalue)
                if options.tests and j < options.test_iterations:
                    for test in smallest:
                        pvalues[f"{test} min (Bonferroni)"].append(min(1.0, smallest[test] * case.dim))

            metrics["joint"].append((index, interval, float(np.mean(joint))))
            means = [float(np.mean(values)) for values in marginal]
            for axis in range(case.dim):
                metrics[f"marginal {axis_names[axis]}"].append((index, interval, means[axis]))
            metrics["marginal mean"].append((index, interval, float(np.mean(means))))

        if not metrics["joint"]:
            continue
        metrics["tests"] = _summarise(pvalues)
        result[buffer] = metrics
    return case.name, result, info


def _cases(mode):
    return CASES_ND[mode] if mode in CASES_ND else CASES_1D[mode]


def _run(job):
    # the cases hold closures, which cannot be sent to another process, they are thus looked up by the key
    key, options = job
    case = next(case for case in _cases(options.mode) if case.key == key)
    start = time.time()
    function = measure_nd if isinstance(case, CaseND) else measure_1d
    name, result, info = function(case, options)
    return name, result, info, time.time() - start


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------

def print_results(results, options):
    metric_names = []
    for _, result, _, _ in results:
        for metrics in result.values():
            for metric in metrics:
                if metric != "tests" and metric not in metric_names:
                    metric_names.append(metric)

    for name, _, info, elapsed in results:
        if info is not None:
            joint = "exact" if info["exact_joint"] else f"numerical, error below {info['joint_error']:.1e} % of MAPE"
            marginal = "exact" if info["exact_marginals"] else f"numerical, error below {info['marginal_error']:.1e}"
            cached = ", reference loaded from cache" if info["cached"] else ""
            source = {"grid": f"grid {info['resolution']}", "samples": f"from {info['samples']} samples",
                      "exact": "exact"}[info["method"]]
            print(f"# {name}: reference {source}, lattice {info['lattice']} per axis; "
                  f"joint CDF {joint}; marginal CDFs {marginal} ({elapsed:.1f} s{cached})")
    print()

    # the same layout as in the R scripts: (interval index starting at 0, value)
    for metric in metric_names:
        for buffer in options.buffers:
            if not any(buffer in result and metric in result[buffer] for _, result, _, _ in results):
                continue
            print(f"{BUFFER_TITLES[buffer]} {metric}:")
            for name, result, _, _ in results:
                if buffer not in result or metric not in result[buffer]:
                    continue
                print(name)
                print("".join(f"({index - 1},{value:.6g})" for index, _, value in result[buffer][metric]))
            print()

    if options.tests:
        print("Goodness of fit tests, p-values: average, minimum, maximum")
        for name, result, _, _ in results:
            for buffer in options.buffers:
                if buffer not in result:
                    continue
                for test, (average, low, high) in result[buffer]["tests"].items():
                    print(f"{test:<22} {name:<20} {buffer}  {average:.6g}  {low:.6g}  {high:.6g}")
            print()


def write_csv(results, options):
    with open(options.csv, "w") as file:
        file.write("mode,distribution,buffer,metric,interval,samples,value\n")
        for name, result, _, _ in results:
            for buffer, metrics in result.items():
                for metric, rows in metrics.items():
                    if metric == "tests":
                        for test, (average, low, high) in rows.items():
                            for statistic, value in (("avg", average), ("min", low), ("max", high)):
                                file.write(f"{options.mode},{name},{buffer},p-value {test} {statistic},,,{value:.9g}\n")
                        continue
                    for index, samples, value in rows:
                        file.write(f"{options.mode},{name},{buffer},{metric},{index},{samples},{value:.9g}\n")


def main():
    parser = argparse.ArgumentParser(description="MAPE and goodness of fit tests of the importance buffers.")
    parser.add_argument("mode", choices=["1d", "params", "circular", "spherical", "2d", "3d", "4d", "5d"])
    parser.add_argument("--data", default=os.environ.get("IMPORTANCE_DATA_DIR") or
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "data"),
                        help="directory with the data files (default: $IMPORTANCE_DATA_DIR, or ../build/data)")
    parser.add_argument("--buffers", nargs="+", default=BUFFERS, choices=BUFFERS, help="buffers to measure")
    parser.add_argument("--only", nargs="+", help="measure only the distributions with these file names, e.g. 3d-shell")
    parser.add_argument("--iterations", type=int, default=10, help="iterations per sample count (default: 10)")
    parser.add_argument("--tests", action="store_true", help="run the Anderson-Darling, Cramer-von Mises and KS tests")
    parser.add_argument("--test-iterations", type=int, default=1,
                        help="number of iterations per sample count used for the tests (default: 1, as in R)")
    parser.add_argument("--untruncated", action="store_true",
                        help="1D: compare with the CDF over the whole real line as the R scripts do, "
                             "instead of the CDF truncated to the sampled domain")
    parser.add_argument("--slice", action="store_true",
                        help="slice the sub-intervals from the file of the longest interval instead of reading all the files")
    parser.add_argument("--reference", type=int, help="nD: resolution of the reference integration grid per axis")
    parser.add_argument("--reference-method", choices=["grid", "samples"],
                        help="nD: reference integrated on a grid, or estimated from samples of an exact sampler "
                             "(default: grid up to 4D, samples in 5D)")
    parser.add_argument("--reference-samples", type=int, default=DEFAULT_REFERENCE_SAMPLES,
                        help=f"nD: number of samples of the reference estimated from samples (default: {DEFAULT_REFERENCE_SAMPLES})")
    parser.add_argument("--lattice", type=int, help="nD: resolution of the joint CDF lattice per axis")
    parser.add_argument("--no-cache", action="store_true",
                        help="nD: do not store the integrated references in <data>/.reference-cache")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random sub-interval offsets")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="number of parallel processes")
    parser.add_argument("--csv", help="write the results to this CSV file")
    options = parser.parse_args()

    cases = _cases(options.mode)
    if options.only:
        cases = [case for case in cases if case.key in options.only]
    if not cases:
        sys.exit("no distribution selected")

    jobs = [(case.key, options) for case in cases]
    if options.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(options.jobs, len(jobs))) as pool:
            results = list(pool.map(_run, jobs))
    else:
        results = [_run(job) for job in jobs]

    if not any(result for _, result, _, _ in results):
        sys.exit(f"no data files found in {options.data}")

    print_results(results, options)
    if options.csv:
        write_csv(results, options)


if __name__ == "__main__":
    main()

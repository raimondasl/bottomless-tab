"""Analytic bound on window truncation for SCM-sampled rows (numerics lens, passed check 'analytic bound').

E_x[posterior mass outside mu +- L sd] = P_prior(|eps_y| > L sd), and the scanned window always contains the initial
one (L = window_sd = 12 for a Gaussian target, laplace_window_sd = 30 for a Laplace target). Transcribed from the
auditor's inline command; the last line adds the Markov bound quoted in the finding (1e6 rows, 1e-6 missed mass).
"""
import math

from scipy.stats import norm

g, lap = 2 * norm.sf(12), math.exp(-30 * math.sqrt(2))
print("Gaussian P(|eps|>12sd)=%.3e" % g, " Laplace P(|eps|>30sd)=%.3e" % lap)
print("Markov: P(row missed mass > 1e-10) <= %.1e (Gaussian), %.1e (Laplace); per 1e6 rows: %.1e" % (g / 1e-10, lap / 1e-10, 1e6 * lap / 1e-10))
print("Markov: P(any of 1e6 rows misses > 1e-6 mass) <= %.1e (Laplace target)" % (1e6 * lap / 1e-6))

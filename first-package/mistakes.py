"""Ten scientific mistakes for one real package: Elasticipy, commit 7cdb388 (2026-12-11), MIT licence.

Chosen from the source and its documentation only; the package's tests were neither opened nor run before this
list was locked (LOCK.txt, committed before the first run). Each entry: id, group, what is wrong, the documented
behaviour it breaks, file, old line, new line. Written by an AI assistant (Claude Opus 5.6), not reviewed by a scientist.
"""
MISTAKES = [
    ("EL1", "physics", "Two definitions of shear strain are mixed up, so every shear modulus comes out twice too large.",
     "C.shear_modulus, example for copper: 77 between [1,0,0] and [0,1,0]", "tensors/elasticity.py",
     "G =  0.25/np.einsum(", "G =  0.5/np.einsum("),
    ("EL2", "physics", "The sideways contraction is divided by the stretch along the wrong direction. Isotropic materials do not show it.",
     "nu_ij = - d eps_jj / d eps_ii", "tensors/elasticity.py",
     "denom = np.einsum(ein_str,Sfull, u, u, u, u)", "denom = np.einsum(ein_str,Sfull, v, v, v, v)"),
    ("EL3", "physics", "Softening with temperature is counted from zero degrees instead of from the reference temperature.",
     "theta = (T - T0) / (Tm - T0)", "plasticity.py",
     "theta = (T - self.T0) / (self.Tm - self.T0)\n            theta = np.clip", "theta = T / self.Tm\n            theta = np.clip"),
    ("EL4", "physics", "Tension and compression are swapped in the triaxiality of a stress state.",
     "simple tension gives 1/3", "tensors/stress_strain.py",
     "return self.I1 / self.von_mises() / 3", "return -self.I1 / self.von_mises() / 3"),
    ("EL5", "physics", "The change of volume is forgotten when a stress is referred back to the undeformed shape.",
     "P = J sigma F^-T", "tensors/finite_strain.py",
     "return self.J * stress.dot(Finv.T)", "return stress.dot(Finv.T)"),
    ("EL6", "units", "A friction angle given in degrees is used as if it were in radians.",
     "degrees: whether the friction angle is given in degrees, default True", "yield_criteria.py",
     "            phi = np.radians(phi)\n        if fit == 'outside':", "            phi = 1.0 * phi\n        if fit == 'outside':"),
    ("EL7", "units", "The decimal logarithm of the strain rate is used with a constant that belongs to the natural logarithm.",
     "1 + C log(rate / reference rate), Johnson-Cook, natural logarithm", "plasticity.py",
     "np.log(eps_dot / self.eps_dot_ref)", "np.log10(eps_dot / self.eps_dot_ref)"),
    ("EL8", "statistics", "In the average over all directions, directions near the poles count as much as those near the equator.",
     "mean value along all directions in the 3D space", "spherical_function.py",
     "    sine = np.sin(theta)\n", "    sine = np.ones_like(theta)\n"),
    ("EL9", "statistics", "Random directions are drawn from a cube, so directions towards its corners come up too often.",
     "projections over the unit sphere are uniformly distributed", "spherical_function.py",
     "u = rng.normal(size=(n_evals, 3))", "u = rng.uniform(-1, 1, size=(n_evals, 3))"),
    ("EL10", "data handling", "Two measured shear strengths are attached to each other's planes.",
     "2L sigma_23^2 + 2M sigma_13^2, with tau23 and tau13 given by name", "yield_criteria.py",
     "L = 0.5 / tau23 ** 2\n        M = 0.5 / tau13 ** 2", "L = 0.5 / tau13 ** 2\n        M = 0.5 / tau23 ** 2"),
]

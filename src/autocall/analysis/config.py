"""Reference settings shared by every pricing script: change them here only."""

from autocall.product import AutocallSpec

BASE_SPEC = AutocallSpec()
# The coupon is solved so the model value is 0.98; issue is at par, so 2% is the issuer margin.
TARGET_PRICE = 0.98

# Daily grid: the log-Euler scheme has an O(dt) weak error, mostly on the digital legs, and a
# coarser grid overstates the solved coupon. validation.json (timestep_convergence) has the check.
REFERENCE_MC = {"n_paths": 400_000, "steps_per_year": 252, "seed": 20261023, "antithetic": True}

# Worst-of basket for the Black-Scholes basket variants.
BASKET = ("TTE.PA", "MC.PA", "SAN.PA")

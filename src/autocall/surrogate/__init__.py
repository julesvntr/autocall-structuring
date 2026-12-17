"""MLP surrogate of the worst-of autocall price, after Huge and Savine (2020).

The network learns the two legs of the affine price, A (redemption) and K (PV of one
unit of annual coupon rate), as functions of (sigma, rho, r, q, B, T) under multi-asset
Black-Scholes. price(c) = A + c K, and the coupon for a target price P is (P - A) / K.
"""

from autocall.surrogate.data import FEATURES, Domain, mc_legs, sobol_params, training_labels
from autocall.surrogate.model import Architecture, SurrogateMLP, load_surrogate, save_surrogate
from autocall.surrogate.payoff import cashflow_components, discounted_legs
from autocall.surrogate.simulate import sample_basket, sample_worst_of, simulate_bs_basket

__all__ = [
    "FEATURES",
    "Architecture",
    "Domain",
    "SurrogateMLP",
    "cashflow_components",
    "discounted_legs",
    "load_surrogate",
    "mc_legs",
    "sample_basket",
    "sample_worst_of",
    "save_surrogate",
    "simulate_bs_basket",
    "sobol_params",
    "training_labels",
]

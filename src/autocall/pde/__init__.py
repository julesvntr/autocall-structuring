"""Deterministic PDE pricer of the autocallable note (Crank-Nicolson on the local-vol PDE in x = ln(S/F)).

Conventions are in `autocall.pde.solver`.
"""

from autocall.pde.solver import (
    EUROPEAN_KINDS,
    PDE_BUMPS,
    REFERENCE_PDE,
    PDEGrid,
    PDEResult,
    ValueGrid,
    apply_observation,
    european_terminal,
    greeks_pde,
    hard_weights,
    interp_cubic,
    observation_weights,
    price_european,
    price_pde,
    spot_profile,
)

__all__ = [
    "EUROPEAN_KINDS",
    "PDE_BUMPS",
    "REFERENCE_PDE",
    "PDEGrid",
    "PDEResult",
    "ValueGrid",
    "apply_observation",
    "european_terminal",
    "greeks_pde",
    "hard_weights",
    "interp_cubic",
    "observation_weights",
    "price_european",
    "price_pde",
    "spot_profile",
]

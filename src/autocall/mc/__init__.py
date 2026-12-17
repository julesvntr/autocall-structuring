"""Monte Carlo simulation and pricing on simulated paths.

The engine names are imported eagerly. The stochastic-local-vol names (`autocall.mc.slv`) are
loaded on first access (PEP 562), so that `import autocall.mc` does not import the market layer.
"""

from typing import TYPE_CHECKING

from autocall.mc.engine import (
    DEFAULT_BATCH_SIZE,
    black_call,
    black_digital_call,
    black_digital_put,
    black_put,
    build_time_grid,
    price_note,
    simulate_black_scholes,
    simulate_bs_basket,
    simulate_local_vol,
)

if TYPE_CHECKING:  # static view of the lazy names, nothing imported at run time
    from autocall.mc.slv import (
        Leverage,
        VarianceFactor,
        calibrate_leverage,
        conditional_mean,
        digital_check,
        forward_start_vols,
        simulate_heston,
        simulate_slv,
        summarize_checks,
        vanilla_check,
    )

_SLV_EXPORTS = (
    "Leverage",
    "VarianceFactor",
    "calibrate_leverage",
    "conditional_mean",
    "digital_check",
    "forward_start_vols",
    "simulate_heston",
    "simulate_slv",
    "summarize_checks",
    "vanilla_check",
)


def __getattr__(name: str):
    if name in _SLV_EXPORTS:
        from autocall.mc import slv

        return getattr(slv, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SLV_EXPORTS))


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "black_call",
    "black_digital_call",
    "black_digital_put",
    "black_put",
    "build_time_grid",
    "price_note",
    "simulate_black_scholes",
    "simulate_bs_basket",
    "simulate_local_vol",
    # lazily loaded names of autocall.mc.slv, spelled out because a starred tuple is not a static `__all__`
    "Leverage",
    "VarianceFactor",
    "calibrate_leverage",
    "conditional_mean",
    "digital_check",
    "forward_start_vols",
    "simulate_heston",
    "simulate_slv",
    "summarize_checks",
    "vanilla_check",
]

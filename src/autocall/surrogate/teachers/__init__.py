"""Monte Carlo models (teachers) the surrogate learns the worst-of autocall price from.

`base` holds what they share; each module named in `TEACHER_NAMES` defines its `TEACHER`,
imported on demand through `get_teacher`.
"""

from __future__ import annotations

from importlib import import_module

from autocall.surrogate.teachers.base import (
    BARRIER,
    BS_FEATURES,
    CORRELATION_LIMITS,
    DIV,
    LEG_KEYS,
    MATURITY,
    MATURITY_NAME,
    MODEL_KEYS,
    PAYOFF_RULES,
    RATE,
    REQUIRED_FEATURES,
    TRANSFORMS,
    Feature,
    Teacher,
    TeacherMLP,
    boundary_mask,
    bs_columns,
    correlation_feature,
    design,
    jump_compensator,
    load_teacher_model,
    mc_legs,
    path_diagnostics,
    path_legs,
    sample_jump_counts,
    save_teacher_model,
    training_labels,
)

TEACHER_NAMES = ("bs", "merton", "heston", "bates", "cev", "regime")


def get_teacher(name: str) -> Teacher:
    if name not in TEACHER_NAMES:
        raise ValueError(f"unknown teacher {name!r}: expected one of {TEACHER_NAMES}")
    teacher = import_module(f"{__name__}.{name}").TEACHER
    if not isinstance(teacher, Teacher) or teacher.name != name:
        raise ValueError(f"autocall.surrogate.teachers.{name}.TEACHER must be a Teacher named {name!r}")
    return teacher


__all__ = [
    "BARRIER",
    "BS_FEATURES",
    "CORRELATION_LIMITS",
    "DIV",
    "LEG_KEYS",
    "MATURITY",
    "MATURITY_NAME",
    "MODEL_KEYS",
    "PAYOFF_RULES",
    "RATE",
    "REQUIRED_FEATURES",
    "TEACHER_NAMES",
    "TRANSFORMS",
    "Feature",
    "Teacher",
    "TeacherMLP",
    "boundary_mask",
    "bs_columns",
    "correlation_feature",
    "design",
    "get_teacher",
    "jump_compensator",
    "load_teacher_model",
    "mc_legs",
    "path_diagnostics",
    "path_legs",
    "sample_jump_counts",
    "save_teacher_model",
    "training_labels",
]

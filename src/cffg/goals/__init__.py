"""Author sample goals and lower supported rules into graph factors."""

import numpy as np

from .authoring import CategoricalRule, var
from .numeric import NumericRule, all_of, any_of
from .numeric_values import vector
from .timing import episode, next_steps

__all__ = [
    "CategoricalRule", "NumericRule", "all_of", "any_of", "episode", "lower",
    "next_steps", "var", "vector",
]


def lower(template, arrays, *, bindings, goals, dtype=np.float32):
    """Lower named sample goals into a template and its parameter arrays."""
    from cffg.goals.lowering import lower as lower_template

    return lower_template(template, arrays, bindings=bindings, goals=goals, dtype=dtype)

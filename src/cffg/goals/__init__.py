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
    """Lower named sample goals into a template and its parameter arrays.

    Map each logical name to an edge name or an explicit binding record.
    A single supported observation output facing a preference or GOAL port
    selects a predicted observation. Other edges default to state or action.
    Use a record for ordered labels, units, or a different interpretation.
    """
    from cffg.goals.lowering import lower as lower_template

    return lower_template(template, arrays, bindings=bindings, goals=goals, dtype=dtype)

"""Build native planning layouts from a committed prefix of real goal evidence."""

from copy import deepcopy

import numpy as np

from cffg.core import FactorAxisMap, GaussianPlanSpec
from cffg.core.ir import BlobRef, ConstraintKind, FactorSpec, PortRole, VariableSpec
from cffg.core.validate import validate
from cffg.goals import lower
from cffg.goals.authoring import specialize_domains
from cffg.goals.numeric import validate_numeric_units
from cffg.goals.timing import GoalProgress


class RollingGoals:
    def __init__(self, plan, arrays, bindings, goals, monitors, horizon, dtype):
        self.base = deepcopy(plan)
        self.arrays = {k: np.array(v, copy=True) for k, v in arrays.items()}
        self.bindings = bindings.fields
        if set(goals) & set(monitors):
            raise ValueError("goals and monitors must have distinct IDs")
        named = {}
        for name, declaration in {**goals, **monitors}.items():
            try:
                named[name] = specialize_domains(
                    declaration, self.bindings, bindings.domains
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"goal or monitor {name!r}: {error}") from error
        self.goals = {name: named[name] for name in goals}
        self.initial = GoalProgress(named)
        self.horizon = horizon
        self.dtype = dtype
        self.slices = []
        for name, declaration in named.items():
            try:
                validate_numeric_units(declaration, self.bindings)
            except ValueError as error:
                raise ValueError(f"{name!r}: {error}") from error
            for logical in declaration.names:
                if logical not in self.bindings:
                    raise ValueError(f"{name!r}: missing binding for {logical!r}")
                if name in goals and not self.bindings[logical].get("edges"):
                    raise ValueError(
                        f"goal {name!r} on {logical!r} has no planning edge"
                    )
                rule = declaration.rule
                if logical in bindings.domains and hasattr(
                    rule, "_utilities_for_domain"
                ):
                    domain = bindings.domains[logical]
                    if domain is not None and domain[0] == "discrete":
                        rule._utilities_for_domain(
                            domain[1], labels=self.bindings[logical].get("labels")
                        )
        self.paths = {
            k: g
            for k, g in self.goals.items()
            if g.method not in ("each_step", "at_step")
        }
        action_axes = set()
        if (isinstance(plan.agent, GaussianPlanSpec)
                and plan.agent.indices != tuple(range(len(plan.agent.commands)))):
            action_axes = FactorAxisMap(plan).connected(plan.agent.action)
        for i in range(horizon):
            row = {}
            for name, field in self.bindings.items():
                if not field.get("edges"):
                    continue
                value = {"edge": field["edges"][i], "role": field["role"]}
                if field["role"] == "action" and value["edge"] in action_axes:
                    value["indices"] = plan.agent.indices
                if "labels" in field:
                    value["labels"] = field["labels"]
                domain = bindings.domains.get(name)
                if (
                    domain is not None
                    and domain[0] in ("gaussian", "interval")
                    and "units" in field
                ):
                    value["units"] = field["units"]
                if "generators" in field:
                    value["generator"] = field["generators"][i]
                row[name] = value
            self.slices.append(row)
        self.future_gfe = False
        self._check_future_slices()

    def _sample_names(self, step):
        return tuple(
            name
            for name, goal in sorted(self.goals.items())
            if (
                goal.method == "each_step"
                or (goal.method == "at_step" and goal.step == step)
            )
            and (goal.over.length is None or step <= goal.over.length)
        )

    def _check_future_slices(self):
        # From this relative slice, the absolute step only increases. The
        # active set changes at a finite set of authored bounds, even if an
        # at_step deadline is billions of ticks away.
        changes = set()
        for goal in self.goals.values():
            if goal.method == "at_step":
                changes.update((goal.step, goal.step + 1))
            elif goal.method == "each_step" and goal.over.length is not None:
                changes.add(goal.over.length + 1)
        if not changes:
            return
        combinations = {step: self._sample_names(step) for step in changes}
        for i in range(self.horizon):
            seen = {
                self._sample_names(i + 1),
                (),
            }  # initial layout lowered by constructor
            for step, names in combinations.items():
                if step > i + 1 and names not in seen:
                    t, _ = self._lower_slice(self.base, self.arrays, i, names)
                    self.future_gfe |= any(c.kind is ConstraintKind.P_SUBSTITUTION for c in t.constraints)
                    seen.add(names)

    def _lower_slice(self, template, points, i, names):
        try:
            return lower(
                template,
                points,
                bindings=self.slices[i],
                goals={name: self.goals[name].rule for name in names},
                dtype=self.dtype,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"planning slice {i + 1}, goals {names}: {exc}") from exc

    def layout(self, progress):
        """A fixed each-step declaration keeps exactly one compiled layout all episode."""
        rows = [[] for _ in range(self.horizon)]
        for name, goal in sorted(self.goals.items()):
            if name in self.paths:
                continue
            record = progress.prefix(name)
            if record["closed"]:
                continue
            for i in range(self.horizon):
                t = record["ticks"] + i + 1
                if goal.over.length is not None and t > goal.over.length:
                    break
                if goal.method == "each_step" or goal.step == t:
                    rows[i].append(name)
        paths = []
        for name in sorted(self.paths):
            p = progress.prefix(name)
            goal = self.paths[name]
            timed = goal.over.length is not None or goal.method == "enter_and_hold"
            # Undated Boolean paths use the automaton state alone. A new
            # real tick with the same state does not change the forecast graph.
            paths.append(
                (name, p["closed"], p["ticks"] if timed else None, p["attainable"])
            )
        return tuple(map(tuple, rows)), tuple(paths)

    def lower(self, progress, layout):
        template, points = self.base, self.arrays
        rows, _ = layout
        for i, names in enumerate(rows):
            if names:
                template, points = self._lower_slice(template, points, i, names)
        if self.paths:
            from cffg.goals.forecast import lower_forecasts

            template, points = lower_forecasts(
                template,
                points,
                bindings=self.bindings,
                goals=self.paths,
                progress=progress,
                dtype=self.dtype,
            )
        deferred = {
            edge for field in self.bindings.values() for edge in field.get("edges", ())
        }
        open_ports = [
            port
            for port in template.ports.values()
            if port.variable in deferred
            and port.role in (PortRole.GOAL, PortRole.GLUE)
            and template.variables[port.variable].family == "discrete"
        ]
        if open_ports:
            template, points = deepcopy(template), dict(points)
            for port in open_ports:
                self._marginalize(template, points, port)
            validate(template)
        return template, points

    def _marginalize(self, template, points, port):
        # A normalized channel to one certain outcome has likelihood one on
        # every input. Its log evidence is zero even as the horizon slides.
        occupied = (
            set(template.variables)
            | set(template.factors)
            | set(template.blobs)
            | set(points)
        )
        paths = {b.path for b in template.blobs.values()}
        i = 0
        while True:
            node, unit = f"unused_goal_channel_{i}", f"unused_goal_outcome_{i}"
            if not ({node, unit} & occupied or {node + ".npy", unit + ".npy"} & paths):
                break
            i += 1
        del template.ports[port.name]
        edge = port.variable
        template.variables[unit] = VariableSpec(unit, 1)
        points[node] = np.ones(
            (1, template.variables[edge].cardinality), dtype=self.dtype
        )
        points[unit] = np.ones(1, dtype=self.dtype)
        template.factors[node] = FactorSpec(
            node, "matrix_cat", {"in": edge, "out": unit}, param_blobs={"matrix": node}
        )
        template.factors[unit] = FactorSpec(
            unit, "categorical", {"out": unit}, param_blobs={"statistic": unit}
        )
        for key in (node, unit):
            template.blobs[key] = BlobRef(key, key + ".npy")

    def cutoffs(self, progress):
        if not self.paths:
            return {}
        from cffg.goals.forecast import forecast_cutoffs

        return forecast_cutoffs(self.paths, progress, self.horizon)

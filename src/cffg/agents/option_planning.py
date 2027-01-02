"""Finite Gaussian planning inputs with a separate renewal clock."""

from dataclasses import replace

import numpy as np

from cffg.agents._feedback import _reading


class OptionTable:
    """A slow choice binds one DATA row while fast control keeps solving."""

    def __init__(self, spec, arrays, clock, engine, dtype, ranges):
        if clock is None or clock.gate is None:
            raise ValueError("planning options require a filter termination gate")
        self.gate = clock.gate
        self.names = tuple(name for name, _ in self.gate.durations)
        if self.names != spec.names:
            raise ValueError("planning option names must match the gate in order")
        self.port = spec.port
        width = engine.arena.gauss_data[self.port][1]
        rows = arrays[spec.values]
        if rows.shape != (len(self.names), width):
            raise ValueError("expected one Gaussian DATA row per planning option")
        self.rows = {
            key: _reading(row, width, dtype, self.port, is_range=self.port in ranges)
            for key, row in zip(self.names, rows, strict=True)
        }

    def active(self, cursor):
        interval = cursor.phase.interval_for()
        return interval.action if interval is not None and interval.end is None else None

    def fallback(self, cursor, initial):
        if cursor.episode_tick == 0:
            return initial
        return self.names[self.gate.index(cursor.execution.applied)]

    def propose(self, agent, data):
        """Retain diagnostics for the selected option only. Break ties in declaration order."""
        active = self.active(agent.cursor)
        names = self.names if active is None else (active,)
        best = None
        scores = []
        try:
            for name in names:
                row = agent._new_decision({**data, self.port: self.rows[name]})
                scores.append((name, row.free_energy))
                if best is None or row.free_energy < best.free_energy:
                    best = replace(row, option=name)
                    result, branches = agent.last_plan_result, agent.last_conditional_plans
        finally:
            agent._clear_plan()
        agent._last_plan_result, agent._last_conditional_plans = result, branches
        return replace(best, option_held=active is not None, option_scores=tuple(scores))

    def restore(self, decision, record, cursor, initial):
        if (not isinstance(record, dict) or set(record) != {"selected", "scores"}
                or record["selected"] not in self.names or not isinstance(record["scores"], list)):
            raise ValueError("invalid pending planning option")
        active = self.active(cursor)
        selected = record["selected"]
        names = self.names if active is None else (active,)
        if decision.held:
            names = ()
            if selected != self.fallback(cursor, initial):
                raise ValueError("invalid option fallback")
        rows = record["scores"]
        if (len(rows) != len(names)
                or any(not isinstance(row, list) or len(row) != 2 or row[0] != name
                       or type(row[1]) is not float or not np.isfinite(row[1])
                       for row, name in zip(rows, names, strict=True))):
            raise ValueError("invalid pending option scores")
        if rows and min(rows, key=lambda row: row[1]) != [selected, decision.free_energy]:
            raise ValueError("pending option disagrees with its scores")
        return replace(decision, option=selected, option_held=active is not None,
                       option_scores=tuple(map(tuple, rows)))

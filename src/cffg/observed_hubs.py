"""Exact conditional schedules for categorical DATA leaves of equality trees."""

from collections import defaultdict
from functools import cached_property, lru_cache

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from cffg.compiled import NEG
from cffg.execution.categorical_program import builtin_bp
from cffg.execution.categorical_forest import PackedForest
from cffg.runtime_types import _replace
from cffg.schedule import (
    Schedule, _compile_rounds, _island_nodes_and_links, _round_stages, build_rounds,
)
from cffg.schedule_program import make_exact_unit, make_propagate


class ObservedHubs:
    def __init__(self, arena, program, energy, bucket_policy, stage_unroll_limit):
        self.arena = arena
        self.packed = PackedForest(arena) if bucket_policy == "auto" and builtin_bp(arena) else None
        self.stage_unroll_limit = stage_unroll_limit
        self.raw_step = program.step
        self.unpadded_colored_stages = len(program.schedule.stages) if bucket_policy == "none" else None
        self.energy = energy
        self.nodes, self.links, _ = _island_nodes_and_links(arena)
        pairs = {
            int(slot): ("disc", gi, mi)
            for gi, group in enumerate(arena.groups)
            if group.type == "equality" and group.kernel is None and group.mode == "bp"
            for mi, slots in enumerate(group.gather)
            for slot in slots
        }
        equality = set(pairs.values())
        self.neighbors = defaultdict(list)
        for a, b in self.links:
            if a in equality and b in equality:
                self.neighbors[a].append(b)
                self.neighbors[b].append(a)
        self.ports = {}
        for port, slot in arena.data_slots.items():
            start, stop = arena.message_starts[slot:slot + 2]
            if slot in pairs and stop - start > 1:
                self.ports[port] = (pairs[slot], slice(start, stop))
        self.for_mask = lru_cache(maxsize=16)(self._build)

    def mask(self, state):
        if not self.ports:
            return ()
        messages = np.asarray(state.messages)
        active = []
        for port, (_, indices) in self.ports.items():
            external = messages[indices]
            if np.count_nonzero(external == 0) == 1 and np.all((external == 0) | (external == NEG)):
                active.append(port)
        return tuple(active)

    def _build(self, ports):
        if not ports:
            return None
        depths = defaultdict(list)
        removed = set()
        for port in ports:
            root = self.ports[port][0]
            if root in removed:
                continue
            component = {root: 0}
            queue = [root]
            for node in queue:
                for other in self.neighbors[node]:
                    if other not in component:
                        queue.append(other)
                        component[other] = component[node] + 1
            if sum(len(self.neighbors[n]) for n in component) != 2 * (len(component) - 1):
                continue
            removed.update(component)
            for node, depth in component.items():
                depths[depth].append(node)
        if not removed:
            return None
        residual = [node for node in self.nodes if node not in removed]
        links = [(a, b) for a, b in self.links if a not in removed and b not in removed]
        rounds = build_rounds(residual, links)
        if rounds is None:
            return None
        # Send the hard evidence away from its external port. After the forest
        # solves, the reverse pass sends each likelihood back toward the port.
        hubs = [_round_stages(sorted(depths[d])) for d in sorted(depths)]
        forest = [_round_stages(r) for r in rounds]
        stages = tuple(_compile_rounds(hubs) + _compile_rounds(forest)
                       + _compile_rounds(forest[::-1]) + _compile_rounds(hubs[::-1]))
        if (self.unpadded_colored_stages is not None and len(stages) > self.stage_unroll_limit
                and len(stages) >= self.unpadded_colored_stages):
            return None
        schedule = Schedule("two_pass", reason="observed DATA: " + ", ".join(ports),
                            stages=stages, rounds=len(hubs) + len(forest))
        @lru_cache(maxsize=1)
        def reference():
            propagate = make_propagate(self.arena, stages)
            return eqx.filter_jit(make_exact_unit(self.arena, propagate, self.raw_step, self.energy))

        if self.packed is not None and len(stages) > self.stage_unroll_limit:
            return schedule, self.packed.unit(tuple(ports), stages, reference)
        return schedule, reference()

    @cached_property
    def inferred(self):
        result = np.zeros(self.arena.message_starts[-1], dtype=bool)
        for group in self.arena.groups:
            for slot in np.asarray(group.scatter).flat:
                lo, hi = self.arena.message_starts[slot:slot + 2]
                result[lo:hi] = True
        return result

    def reset_changed_evidence(self, before, after, observations, lifecycle):
        updated = set(observations) & self.ports.keys()
        if not updated:
            return after
        old = np.asarray(before.messages)
        new = np.asarray(after.messages)
        if all(np.array_equal(old[self.ports[p][1]], new[self.ports[p][1]]) for p in updated):
            return after
        # Hard zeros inferred from a previous reading are stale after rebinding.
        # Keep every external message, including ports omitted in this update.
        if not np.any(old[self.inferred] == NEG) or not np.isfinite(old[self.inferred]).all():
            return after
        values = jnp.where(self.inferred, lifecycle.uniform_messages(), after.messages)
        return _replace(after, messages=values)

"""Host dependency analysis and the numeric row operands for directed stages."""

from dataclasses import dataclass
from itertools import groupby
from math import prod
from typing import NamedTuple

import jax
import numpy as np

from cffg.compiler.capacity import bucket
from cffg.vm.execution.hmm_scan import hmm_roles, hmm_shape
from cffg.vm.execution.scans import _classify_scan, _scan_group_of, register_selectors
from cffg.vm.schedule import BatchStage, ScanElem, ScanStage


@dataclass(frozen=True)
class _Slice:
    start: int
    stop: int
    shape: tuple

    def read(self, values):
        return values[self.start : self.stop].reshape(self.shape)


@dataclass(frozen=True)
class _Element:
    kind: str
    group: int
    rows: _Slice


@dataclass(frozen=True)
class _Stage:
    elements: tuple[_Element, ...]
    length: int | None
    registers: tuple | None
    initial: tuple
    hmm_matrix: int | None
    mode: _Slice | None = None


@jax.tree_util.register_static
@dataclass(frozen=True)
class StageLayout:
    stages: tuple[_Stage, ...]
    branches: tuple = ()
    width: int = 0
    instruction_count: int = 0


class StageTables(NamedTuple):
    layout: StageLayout
    indices: jax.Array

    @classmethod
    def build(cls, arena, stages, unroll_limit=4):
        if arena.reservation is not None and stages:
            return cls.reserved(arena, stages)
        blocks = []
        cursor = 0

        def append(values):
            nonlocal cursor
            values = np.asarray(values, dtype=np.int32)
            interval = _Slice(cursor, cursor + values.size, values.shape)
            cursor += values.size
            blocks.append(values.ravel())
            return interval

        compiled = []

        def signature(stage):
            return (
                (stage.kind, stage.group, len(stage.rows))
                if isinstance(stage, BatchStage)
                else None
            )

        def folded():
            for key, run in groupby(stages, signature):
                run = tuple(run)
                if key is not None and len(run) > unroll_limit:
                    kind, group, _ = key
                    yield (
                        ScanStage(
                            len(run),
                            (ScanElem(kind, group, np.stack([s.rows for s in run])),),
                        ),
                        True,
                    )
                else:
                    yield from ((stage, False) for stage in run)

        for stage, folded_run in folded():
            if isinstance(stage, BatchStage):
                element = _Element(stage.kind, stage.group, append(stage.rows))
                compiled.append(_Stage((element,), None, None, (), None))
                continue
            plans = _classify_scan(arena, stage)
            roles = None if plans is None else hmm_roles(arena, stage, plans)
            metas = []
            for elem in stage.elems:
                group = _scan_group_of(arena, elem)
                metas.append(
                    (elem, group, group.gather[elem.rows], group.scatter[elem.rows])
                )
            routing = None if folded_run else register_selectors(metas, stage.length)
            register_mode = routing is not None
            initial = []
            selectors = []
            if not folded_run:
                for ei, (elem, group, _, scatter) in enumerate(metas):
                    indices = (
                        routing[ei]
                        if register_mode
                        else [np.zeros_like(elem.rows) for _ in group.roles]
                    )
                    selectors.append(tuple(append(source) for source in indices))
                    for role in range(len(group.roles)):
                        if elem.kind == "gauss" and role in group.observed_roles:
                            continue
                        slots = scatter[0, :, role]
                        initial.append(
                            (
                                (ei, role),
                                append(
                                    arena.message_starts[slots]
                                    if elem.kind == "disc"
                                    else slots
                                ),
                            )
                        )
            elements = tuple(
                _Element(e.kind, e.group, append(e.rows)) for e in stage.elems
            )
            mode = append(
                [
                    2 if roles is not None else int(register_mode),
                    roles[2] if roles else 0,
                ]
            )
            compiled.append(
                _Stage(
                    elements,
                    stage.length,
                    tuple(selectors) if not folded_run else None,
                    tuple(initial),
                    hmm_shape(arena, stage),
                    mode,
                )
            )
        return cls(
            StageLayout(tuple(compiled)),
            jax.device_put(np.concatenate(blocks) if blocks else np.empty(0, np.int32)),
        )

    @classmethod
    def batch_stream(cls, stages):
        """Pack a long directed pass without duplicating equal-shaped rule bodies."""
        branches = {}
        instructions, rows = [], []
        offset = 0
        for stage in stages:
            key = stage.kind, stage.group, len(stage.rows)
            selector = branches.setdefault(key, len(branches) + 1)
            instructions.append((selector, offset))
            rows.append(stage.rows)
            offset += len(stage.rows)
        addresses = np.concatenate((np.asarray(instructions).ravel(), *rows)).astype(
            np.int32
        )
        return cls(
            StageLayout((), tuple(branches), instruction_count=len(stages)),
            jax.device_put(addresses),
        )

    @classmethod
    def reserved(cls, arena, stages):
        spec = arena.reservation
        groups = {
            "disc": arena.reserved_layout.groups,
            "gauss": arena.gauss_groups,
            "ef": arena.ef_groups,
        }
        branches = []
        selectors = {}
        for kind, plans in groups.items():
            for index, plan in enumerate(plans):
                if getattr(plan, "mode", "bp") != "bp" or (
                    kind == "gauss"
                    and plan.kernel is not None
                    and plan.kernel.binding.iterative
                ):
                    continue
                # Bound temporary joint tensors for large discrete kernels.
                # Each tile is a subset of one independent depth/color class.
                cells = (
                    prod(plan.cards)
                    if kind == "disc"
                    and plan.kernel is not None
                    and plan.kernel.binding.dense_log_parameter
                    else 1
                )
                size = min(
                    spec.stage_rows or 8, spec.rows(plan), max(1, 32768 // cells)
                )
                branches.append((kind, index, size))
                selectors[kind, index] = (len(branches), size)
        # One instruction fires independent rows. A fixed tile bounds the
        # cost of narrow stages even for a very large homogeneous group.
        width = spec.stage_rows or 8
        instructions = []

        def emit(kind, group, rows):
            if kind == "disc":
                group, offset = arena.reserved_layout.stage_rows[group]
                rows = np.asarray(rows) + offset
            selector, size = selectors[kind, group]
            for start in range(0, len(rows), size):
                tile = rows[start : start + size]
                instruction = np.full(width + 1, -1, dtype=np.int32)
                instruction[0] = selector
                instruction[1 : len(tile) + 1] = tile
                instructions.append(instruction)

        for stage in stages:
            if isinstance(stage, BatchStage):
                emit(stage.kind, stage.group, stage.rows)
            else:
                for i in range(stage.length):
                    for element in stage.elems:
                        emit(element.kind, element.group, element.rows[i])
        length = bucket(len(instructions), spec.stages)
        program = np.zeros((length, width + 1), np.int32)
        program[: len(instructions)] = instructions
        return cls(StageLayout((), tuple(branches), width), jax.device_put(program))

    @property
    def registerized(self):
        values = np.asarray(self.indices)
        return tuple(
            bool(values[s.mode.start])
            for s in self.layout.stages
            if s.length is not None
        )

    def stages(self):
        for plan in self.layout.stages:
            if plan.length is None:
                (elem,) = plan.elements
                yield (
                    BatchStage(elem.kind, elem.group, elem.rows.read(self.indices)),
                    plan,
                    None,
                )
            else:
                elems = tuple(
                    ScanElem(e.kind, e.group, e.rows.read(self.indices))
                    for e in plan.elements
                )
                slots = {
                    key: interval.read(self.indices) for key, interval in plan.initial
                }
                yield ScanStage(plan.length, elems), plan, slots

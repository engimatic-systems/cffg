"""Host dependency analysis and the numeric row operands for directed stages."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import numpy as np

from cffg.execution.hmm_scan import hmm_roles
from cffg.execution.scans import _classify_scan, _scan_group_of, register_slots
from cffg.schedule import BatchStage, ScanElem, ScanStage


@dataclass(frozen=True)
class _Slice:
    start: int
    stop: int
    shape: tuple

    def read(self, values):
        return values[self.start:self.stop].reshape(self.shape)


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
    hmm_roles: tuple | None


@jax.tree_util.register_static
@dataclass(frozen=True)
class StageLayout:
    stages: tuple[_Stage, ...]


class StageTables(NamedTuple):
    layout: StageLayout
    indices: jax.Array

    @classmethod
    def build(cls, arena, stages):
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
        for stage in stages:
            if isinstance(stage, BatchStage):
                element = _Element(stage.kind, stage.group, append(stage.rows))
                compiled.append(_Stage((element,), None, None, (), None))
                continue
            plans = _classify_scan(arena, stage)
            roles = None if plans is None else hmm_roles(arena, stage, plans)
            initial = ()
            if plans is not None and roles is None:
                metas = []
                for elem in stage.elems:
                    group = _scan_group_of(arena, elem)
                    metas.append((elem, group, group.gather[elem.rows], group.scatter[elem.rows]))
                initial = tuple((key, append(arena.message_starts[slots] if stage.elems[key[0]].kind == "disc"
                                             else slots))
                                for key, slots in register_slots(metas, plans).items())
            elements = tuple(_Element(e.kind, e.group, append(e.rows)) for e in stage.elems)
            compiled.append(_Stage(elements, stage.length,
                                   None if plans is None else tuple(map(tuple, plans)), initial, roles))
        return cls(StageLayout(tuple(compiled)),
                   jax.device_put(np.concatenate(blocks) if blocks else np.empty(0, np.int32)))

    @property
    def registerized(self):
        return tuple(s.registers is not None for s in self.layout.stages if s.length is not None)

    def stages(self):
        for plan in self.layout.stages:
            if plan.length is None:
                elem, = plan.elements
                yield BatchStage(elem.kind, elem.group, elem.rows.read(self.indices)), plan, None
            else:
                elems = tuple(ScanElem(e.kind, e.group, e.rows.read(self.indices)) for e in plan.elements)
                slots = {key: interval.read(self.indices) for key, interval in plan.initial}
                yield ScanStage(plan.length, elems), plan, slots

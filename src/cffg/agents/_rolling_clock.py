"""Stage host feedback before dispatching to a window's typed binders."""

from dataclasses import replace

from cffg.core.clock import Event, Execution, TickCursor


_NOT_GIVEN = object()


class RollingClock:
    """One committed cursor and one filter DATA interface per controller."""

    def _start_clock(self, ports, action):
        self._cursor = TickCursor()
        self._clock = self.filter.arena.clock
        self._input_fields = ports
        if self._clock is not None:
            owners = {source.port for source in self._clock.sources if source.port}
            if self._clock.action_port != action or owners != set(ports):
                raise ValueError("clock must match the filter action and observation DATA ports")

    @property
    def cursor(self):
        return self._cursor

    @property
    def tick(self):
        return self.cursor.tick

    @property
    def episode_tick(self):
        return self.cursor.episode_tick

    def _restore_cursor(self, tick, episode_tick, record):
        if self._clock is None:
            return TickCursor(tick, episode_tick)
        staged = TickCursor.restore(self._clock, record)
        if (staged.tick, staged.episode_tick) != (tick, episode_tick):
            raise ValueError("incompatible rolling clock cadence")
        if bool(episode_tick) != (staged.execution is not None):
            raise ValueError("incompatible rolling execution")
        return staged

    def _stage_feedback(self, applied, observation, observations, events, requested):
        if observations is not _NOT_GIVEN:
            if observation is not _NOT_GIVEN:
                raise TypeError("supply observation or observations only once")
            observation = observations
        if self._clock is None:
            if events is not None or isinstance(applied, Execution):
                raise ValueError("explicit events and execution require a filter clock")
            if observation is _NOT_GIVEN:
                raise TypeError("observe requires feedback; use {} for a tick without readings")
            return self.cursor.advance(), applied, observation
        if observation is not _NOT_GIVEN or events is None:
            raise ValueError("clocked feedback requires events, including an empty sequence")
        events = tuple(events)
        execution = applied if isinstance(applied, Execution) else Execution(applied, applied)
        if (events and self.cursor.execution is not None
                and all(isinstance(e, Event) and e.delivery == self.tick for e in events)):
            requested = self.cursor.execution.requested
        if requested is not None:
            declared = replace(execution, requested=requested)
            if execution.requested is not None and execution != declared:
                raise ValueError("request differs from the staged decision")
            execution = declared
        delivery = self.cursor.stage(self._clock, events, execution=execution)
        if delivery.retry:
            return None, None, None
        fields = {name: delivery.writes[port] for port, name in self._input_fields.items()}
        return delivery.cursor, execution.primitive, fields

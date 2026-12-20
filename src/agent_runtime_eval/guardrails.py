"""Strict validation and resource-aware, deterministic action admission."""
from dataclasses import dataclass
from threading import RLock

from pydantic import BaseModel, ValidationError


class SchemaGuard:
    def __init__(self, model: type[BaseModel]):
        self.model = model

    def validate(self, value, *, repair=None, retries=1):
        if retries < 0:
            raise ValueError("negative retry budget")
        for attempt in range(retries + 1):
            try:
                if isinstance(value, (str, bytes)):
                    return self.model.model_validate_json(value, strict=True)
                return self.model.model_validate(value, strict=True)
            except ValidationError as error:
                if repair is None or attempt == retries:
                    raise
                value = repair(value, error)


@dataclass(frozen=True)
class Transition:
    target: str
    acquire: tuple[str, ...] = ()
    release: tuple[str, ...] = ()


class Rejected(ValueError):
    pass


class StateTransitionGuard:
    """One shared FSM per workflow definition, one marking per actor.

    Acquire locks in strictly ascending order. Never wait on contention.
    Reject transitions without a structural path to a lock-free terminal.
    """

    def __init__(self, rules, start="idle", terminal="done"):
        self.rules = dict(rules)
        self.start, self.terminal = start, terminal
        self._states, self._owners = {}, {}
        self._mutex = RLock()

    @staticmethod
    def _move(held, rule):
        locks = set(held)
        for key in rule.acquire:
            if locks and key <= max(locks):
                raise Rejected("lock order or duplicate acquisition")
            locks.add(key)
        for key in rule.release:
            if key not in locks:
                raise Rejected("release without ownership")
            locks.remove(key)
        return rule.target, frozenset(locks)

    def _can_finish(self, marking):
        pending, seen = [marking], set()
        while pending:
            state, held = pending.pop()
            if (state, held) in seen:
                continue
            seen.add((state, held))
            if state == self.terminal:
                if not held:
                    return True
                continue
            for (source, _), rule in self.rules.items():
                if source == state:
                    try:
                        pending.append(self._move(held, rule))
                    except Rejected:
                        continue
        return False

    def state(self, actor):
        with self._mutex:
            return self._states.get(actor, self.start)

    def advance(self, actor, action):
        with self._mutex:
            state = self.state(actor)
            rule = self.rules.get((state, action))
            if state == self.terminal or rule is None:
                raise Rejected(f"{action} forbidden in {state}")
            if any(key in self._owners for key in rule.acquire):
                raise Rejected("resource busy")
            held = {k for k, owner in self._owners.items() if owner == actor}
            target, locks = self._move(held, rule)
            if not self._can_finish((target, locks)):
                raise Rejected("no lock-free exit")
            for key in held - locks:
                del self._owners[key]
            for key in locks:
                self._owners[key] = actor
            self._states[actor] = target
            return target

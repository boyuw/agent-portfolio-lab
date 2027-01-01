"""Typed boundaries: frozen contracts that fail closed.

The original modules accept plain ``int``/``float``/``list`` arguments
and validate the ranges they care about. That is fine inside a toy
simulation, but an *agent* driving the simulation needs a stricter
boundary: a config that arrives as JSON (from a proposer, a file, or
another agent) must be checked completely before anything runs, and
every defect must be a loud, typed rejection -- never a silent
coercion. In particular:

- ``bool`` is not an ``int`` here (``True`` is not a budget of 1);
- NaN and infinities are not probabilities;
- unknown fields are rejected, not ignored (a typo'd field name must
  not silently fall back to a default);
- strings that look like numbers are rejected, not parsed.

Contracts are frozen dataclasses. ``from_dict`` is the only way in
from untyped data; direct construction validates too, via
``__post_init__``, so there is no path that skips validation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from .errors import ValidationError

ALLOCATION_STRATEGIES = ("uniform", "greedy", "lp", "explicit")

# Upper bounds keep a hostile or buggy proposer from asking the
# simulator for unbounded work. They are generous relative to the
# demo (5 workflows, budget 12, 2,000 tasks) and exist so the
# boundary, not the machine, decides what is too much.
MAX_WORKFLOWS = 64
MAX_BUDGET = 4096
MAX_TASKS = 1_000_000


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, tight separators, no NaN.

    Raises :class:`ValidationError` for values JSON cannot represent
    canonically (NaN, infinities, non-string keys, arbitrary objects)
    instead of emitting something a replay could not reproduce.
    """
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"value is not canonical-JSON encodable: {exc}") from exc


def content_hash(value: Any) -> str:
    """SHA-256 over the canonical JSON of ``value``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def require_int(name: str, value: Any, *, lo: int, hi: int) -> int:
    """Return ``value`` if it is a true int in ``[lo, hi]``, else raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an int, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise ValidationError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def require_probability(name: str, value: Any) -> float:
    """Return ``value`` as a float if it is a finite probability."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            f"{name} must be a number, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite, got {result}")
    if not 0.0 <= result <= 1.0:
        raise ValidationError(f"{name} must be in [0, 1], got {result}")
    return result


def require_finite_number(name: str, value: Any, *, lo: float) -> float:
    """Return ``value`` as a float if finite and ``>= lo``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            f"{name} must be a number, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite, got {result}")
    if result < lo:
        raise ValidationError(f"{name} must be >= {lo}, got {result}")
    return result


def require_name(name: str, value: Any) -> str:
    """Return ``value`` if it is a non-empty, stripped string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise ValidationError(f"{name} must not have surrounding whitespace")
    return value


def _reject_unknown_fields(kind: str, data: dict, allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValidationError(f"{kind} has unknown field(s): {', '.join(unknown)}")


@dataclass(frozen=True)
class ExperimentConfig:
    """One fully-specified synthetic experiment.

    ``allocation`` is only meaningful with strategy ``"explicit"``;
    the other strategies derive the allocation from the candidates
    exactly as the original demo does.
    """

    n_workflows: int
    budget: int
    skill: float
    n_tasks: int
    seed: int
    rho: float = 0.0
    overconfidence: float = 0.0
    allocation_strategy: str = "greedy"
    allocation: tuple[int, ...] | None = None
    # Candidate identity seed. Defaults to ``seed`` (demo behavior:
    # candidates and tasks drawn from one seed). The proposer/gate
    # split sets this explicitly so an allocation's indices keep
    # referring to the same workflows while task seeds vary between
    # public and sealed evaluation.
    candidate_seed: int | None = None

    def __post_init__(self) -> None:
        # Frozen dataclass: normalize skill-like fields to float via
        # object.__setattr__ so equality/hashing are type-stable
        # (skill=1 and skill=1.0 are the same config).
        object.__setattr__(
            self, "n_workflows",
            require_int("n_workflows", self.n_workflows, lo=1, hi=MAX_WORKFLOWS),
        )
        object.__setattr__(
            self, "budget",
            require_int("budget", self.budget, lo=1, hi=MAX_BUDGET),
        )
        object.__setattr__(self, "skill", require_probability("skill", self.skill))
        object.__setattr__(
            self, "n_tasks",
            require_int("n_tasks", self.n_tasks, lo=1, hi=MAX_TASKS),
        )
        object.__setattr__(
            self, "seed",
            require_int("seed", self.seed, lo=-(2**63), hi=2**63 - 1),
        )
        object.__setattr__(self, "rho", require_probability("rho", self.rho))
        object.__setattr__(
            self, "overconfidence",
            require_probability("overconfidence", self.overconfidence),
        )
        if self.allocation_strategy not in ALLOCATION_STRATEGIES:
            raise ValidationError(
                f"allocation_strategy must be one of {ALLOCATION_STRATEGIES}, "
                f"got {self.allocation_strategy!r}"
            )
        if self.candidate_seed is not None:
            object.__setattr__(
                self, "candidate_seed",
                require_int(
                    "candidate_seed", self.candidate_seed,
                    lo=-(2**63), hi=2**63 - 1,
                ),
            )
        if self.allocation_strategy == "explicit":
            object.__setattr__(self, "allocation", self._validate_allocation())
        elif self.allocation is not None:
            raise ValidationError(
                "allocation is only allowed with allocation_strategy='explicit'"
            )

    def _validate_allocation(self) -> tuple[int, ...]:
        raw = self.allocation
        if raw is None:
            raise ValidationError(
                "allocation_strategy='explicit' requires an allocation"
            )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
            raise ValidationError("allocation must be a list/tuple of ints")
        if len(raw) != self.n_workflows:
            raise ValidationError(
                f"allocation length {len(raw)} != n_workflows {self.n_workflows}"
            )
        checked = tuple(
            require_int(f"allocation[{i}]", value, lo=0, hi=MAX_BUDGET)
            for i, value in enumerate(raw)
        )
        if sum(checked) != self.budget:
            raise ValidationError(
                f"allocation sums to {sum(checked)}, budget is {self.budget}"
            )
        return checked

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_workflows": self.n_workflows,
            "budget": self.budget,
            "skill": self.skill,
            "n_tasks": self.n_tasks,
            "seed": self.seed,
            "rho": self.rho,
            "overconfidence": self.overconfidence,
            "allocation_strategy": self.allocation_strategy,
            "allocation": list(self.allocation) if self.allocation else None,
            "candidate_seed": self.candidate_seed,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ExperimentConfig":
        """Build from untyped data, rejecting anything unexpected."""
        if not isinstance(data, dict):
            raise ValidationError(
                f"ExperimentConfig must be a dict, got {type(data).__name__}"
            )
        allowed = {
            "n_workflows", "budget", "skill", "n_tasks", "seed", "rho",
            "overconfidence", "allocation_strategy", "allocation",
            "candidate_seed",
        }
        _reject_unknown_fields("ExperimentConfig", data, allowed)
        required = {"n_workflows", "budget", "skill", "n_tasks", "seed"}
        missing = sorted(required - set(data))
        if missing:
            raise ValidationError(
                f"ExperimentConfig missing field(s): {', '.join(missing)}"
            )
        kwargs = dict(data)
        if isinstance(kwargs.get("allocation"), list):
            kwargs["allocation"] = tuple(kwargs["allocation"])
        return cls(**kwargs)

    @property
    def effective_candidate_seed(self) -> int:
        return self.seed if self.candidate_seed is None else self.candidate_seed

    @property
    def config_hash(self) -> str:
        return content_hash(self.to_dict())


@dataclass(frozen=True)
class ExperimentOutcome:
    """The measured result of one experiment (all finite, in range).

    ``lift`` may exceed 1 without bound in principle; it must still
    be finite and non-negative here -- an infinite lift (perfect
    selector) is a claim this boundary refuses to record, matching
    the selection-certificate overclaim discipline.
    """

    best_single: float
    portfolio_accuracy: float
    oracle_accuracy: float
    chance_accuracy: float
    lift: float

    def __post_init__(self) -> None:
        for field in (
            "best_single", "portfolio_accuracy",
            "oracle_accuracy", "chance_accuracy",
        ):
            object.__setattr__(
                self, field, require_probability(field, getattr(self, field))
            )
        object.__setattr__(
            self, "lift", require_finite_number("lift", self.lift, lo=0.0)
        )
        # Invariants of the simulator itself; a violation means the
        # numbers did not come from this simulator (or were tampered).
        if self.oracle_accuracy < self.portfolio_accuracy:
            raise ValidationError("oracle_accuracy < portfolio_accuracy")
        if self.chance_accuracy <= 0.0 or self.chance_accuracy >= 1.0:
            raise ValidationError("chance_accuracy must be in (0, 1)")

    def to_dict(self) -> dict[str, float]:
        return {
            "best_single": self.best_single,
            "portfolio_accuracy": self.portfolio_accuracy,
            "oracle_accuracy": self.oracle_accuracy,
            "chance_accuracy": self.chance_accuracy,
            "lift": self.lift,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ExperimentOutcome":
        if not isinstance(data, dict):
            raise ValidationError("ExperimentOutcome must be a dict")
        allowed = {
            "best_single", "portfolio_accuracy", "oracle_accuracy",
            "chance_accuracy", "lift",
        }
        _reject_unknown_fields("ExperimentOutcome", data, allowed)
        missing = sorted(allowed - set(data))
        if missing:
            raise ValidationError(
                f"ExperimentOutcome missing field(s): {', '.join(missing)}"
            )
        return cls(**data)

    def rounded(self, digits: int = 10) -> dict[str, float]:
        """Outcome as recorded in golden cases / reports."""
        return {key: round(value, digits) for key, value in self.to_dict().items()}

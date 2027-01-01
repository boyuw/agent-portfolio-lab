"""Prompt/config versioning: named, hashed, fail-closed.

An agent run is only reproducible if the exact prompt template and
config that produced it are identified. This module keeps a small
registry of versioned prompt templates and versioned experiment
configs:

- a version label, once registered, is immutable -- re-registering
  the same label with different content raises
  :class:`VersionConflictError` (bump the version instead);
- asking for an unregistered version raises
  :class:`UnknownVersionError` -- there is no "latest" fallback,
  because a silent fallback is how a run becomes unreplayable;
- rendering a prompt is strict: missing variables, extra variables,
  and undeclared placeholders all raise :class:`ValidationError`.

Templates here are selector/judge prompt *shapes* for the toy lab.
Nothing in this repo calls a real model; the registry demonstrates
the versioning contract an agent would need before it did.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Any

from .contracts import ExperimentConfig, content_hash, require_name
from .errors import UnknownVersionError, ValidationError, VersionConflictError

_FORMATTER = string.Formatter()


def _placeholders(template: str) -> set[str]:
    names: set[str] = set()
    for _literal, field, _spec, _conversion in _FORMATTER.parse(template):
        if field is None:
            continue
        if not field or not field.isidentifier():
            raise ValidationError(
                f"prompt template has non-identifier placeholder {field!r}"
            )
        names.add(field)
    return names


@dataclass(frozen=True)
class PromptTemplate:
    """One immutable, versioned prompt template."""

    name: str
    version: str
    template: str
    variables: tuple[str, ...]

    def __post_init__(self) -> None:
        require_name("prompt name", self.name)
        require_name("prompt version", self.version)
        if not isinstance(self.template, str) or not self.template.strip():
            raise ValidationError("prompt template must be a non-empty string")
        if isinstance(self.variables, (str, bytes)) or not isinstance(
            self.variables, (list, tuple)
        ):
            raise ValidationError("prompt variables must be a list/tuple of names")
        variables = tuple(require_name("prompt variable", v) for v in self.variables)
        if len(set(variables)) != len(variables):
            raise ValidationError("prompt variables must be duplicate-free")
        object.__setattr__(self, "variables", variables)
        declared = set(variables)
        used = _placeholders(self.template)
        if used != declared:
            raise ValidationError(
                f"prompt placeholders {sorted(used)} != declared "
                f"variables {sorted(declared)}"
            )

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def template_hash(self) -> str:
        return content_hash(
            {
                "name": self.name,
                "version": self.version,
                "template": self.template,
                "variables": list(self.variables),
            }
        )

    def render(self, values: dict[str, Any]) -> str:
        """Render strictly: exactly the declared variables, all strings."""
        if not isinstance(values, dict):
            raise ValidationError("prompt values must be a dict")
        provided = set(values)
        declared = set(self.variables)
        if provided != declared:
            missing = sorted(declared - provided)
            extra = sorted(provided - declared)
            raise ValidationError(
                f"prompt values mismatch (missing={missing}, extra={extra})"
            )
        for key, value in values.items():
            if not isinstance(value, str):
                raise ValidationError(
                    f"prompt value {key!r} must be a string, "
                    f"got {type(value).__name__}"
                )
        return self.template.format(**values)


class PromptRegistry:
    """Immutable-label registry of prompt templates."""

    def __init__(self) -> None:
        self._by_label: dict[str, PromptTemplate] = {}

    def register(self, prompt: PromptTemplate) -> PromptTemplate:
        if not isinstance(prompt, PromptTemplate):
            raise ValidationError("register() requires a PromptTemplate")
        existing = self._by_label.get(prompt.label)
        if existing is not None:
            if existing.template_hash != prompt.template_hash:
                raise VersionConflictError(
                    f"{prompt.label} already registered with different content"
                )
            return existing
        self._by_label[prompt.label] = prompt
        return prompt

    def get(self, name: str, version: str) -> PromptTemplate:
        label = f"{require_name('prompt name', name)}@{require_name('prompt version', version)}"
        try:
            return self._by_label[label]
        except KeyError:
            raise UnknownVersionError(f"unknown prompt version: {label}") from None

    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_label))


class ConfigRegistry:
    """Immutable-label registry of experiment configs."""

    def __init__(self) -> None:
        self._by_label: dict[str, ExperimentConfig] = {}

    def register(self, label: str, config: ExperimentConfig) -> ExperimentConfig:
        require_name("config label", label)
        if not isinstance(config, ExperimentConfig):
            raise ValidationError("register() requires an ExperimentConfig")
        existing = self._by_label.get(label)
        if existing is not None:
            if existing.config_hash != config.config_hash:
                raise VersionConflictError(
                    f"config {label!r} already registered with different content"
                )
            return existing
        self._by_label[label] = config
        return config

    def get(self, label: str) -> ExperimentConfig:
        require_name("config label", label)
        try:
            return self._by_label[label]
        except KeyError:
            raise UnknownVersionError(f"unknown config version: {label}") from None

    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_label))


def default_prompt_registry() -> PromptRegistry:
    """The lab's selector/judge prompt shapes, versioned."""
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            name="selector-judge",
            version="v1",
            template=(
                "You are the selector. Task type: {task_type}. "
                "Candidate runs:\n{runs}\n"
                "Pick the run most likely to be correct. "
                "Answer with the run index only."
            ),
            variables=("task_type", "runs"),
        )
    )
    registry.register(
        PromptTemplate(
            name="selector-judge",
            version="v2",
            template=(
                "You are the selector. Task type: {task_type}. "
                "Candidate runs (index, signal):\n{runs}\n"
                "Signals are noisy; a higher signal is evidence, not proof. "
                "If no run looks better than chance, say ABSTAIN. "
                "Otherwise answer with the run index only."
            ),
            variables=("task_type", "runs"),
        )
    )
    registry.register(
        PromptTemplate(
            name="proposer-brief",
            version="v1",
            template=(
                "Propose an allocation of {budget} runs across "
                "{n_workflows} workflows. Public eval seeds: {public_seeds}. "
                "You will be judged on held-out seeds you cannot see; "
                "overfitting the public seeds will be blocked."
            ),
            variables=("budget", "n_workflows", "public_seeds"),
        )
    )
    return registry


def default_config_registry() -> ConfigRegistry:
    """Named experiment configs, including the demo's golden config."""
    registry = ConfigRegistry()
    registry.register(
        "demo-greedy@v1",
        ExperimentConfig(
            n_workflows=5, budget=12, skill=0.8, n_tasks=2000, seed=7,
            allocation_strategy="greedy",
        ),
    )
    registry.register(
        "demo-uniform@v1",
        ExperimentConfig(
            n_workflows=5, budget=12, skill=0.8, n_tasks=2000, seed=7,
            allocation_strategy="uniform",
        ),
    )
    registry.register(
        "small-golden@v1",
        ExperimentConfig(
            n_workflows=3, budget=6, skill=0.8, n_tasks=200, seed=11,
            allocation_strategy="greedy",
        ),
    )
    return registry

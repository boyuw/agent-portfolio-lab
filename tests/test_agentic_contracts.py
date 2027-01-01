"""Typed boundaries fail closed; versioning is immutable-label."""

import math

import pytest

from portfolio_lab.agentic.contracts import (
    ExperimentConfig,
    ExperimentOutcome,
    canonical_json,
    content_hash,
)
from portfolio_lab.agentic.errors import (
    UnknownVersionError,
    ValidationError,
    VersionConflictError,
)
from portfolio_lab.agentic.eval_harness import negative_cases
from portfolio_lab.agentic.versioning import (
    ConfigRegistry,
    PromptRegistry,
    PromptTemplate,
    default_config_registry,
    default_prompt_registry,
)

BASE = {
    "n_workflows": 5,
    "budget": 12,
    "skill": 0.8,
    "n_tasks": 2000,
    "seed": 7,
}


def test_valid_config_round_trips():
    config = ExperimentConfig.from_dict(BASE)
    assert ExperimentConfig.from_dict(config.to_dict()) == config
    assert config.allocation_strategy == "greedy"
    assert config.effective_candidate_seed == 7


def test_skill_int_normalizes_to_float():
    config = ExperimentConfig.from_dict({**BASE, "skill": 1})
    assert config.skill == 1.0
    assert isinstance(config.skill, float)


def test_config_is_frozen():
    config = ExperimentConfig.from_dict(BASE)
    with pytest.raises(Exception):
        config.budget = 99  # type: ignore[misc]


def test_config_hash_stable_and_sensitive():
    a = ExperimentConfig.from_dict(BASE)
    b = ExperimentConfig.from_dict(dict(BASE))
    c = ExperimentConfig.from_dict({**BASE, "seed": 8})
    assert a.config_hash == b.config_hash
    assert a.config_hash != c.config_hash


@pytest.mark.parametrize(
    "case", negative_cases(), ids=[c.name for c in negative_cases()]
)
def test_every_negative_case_fails_closed(case):
    with pytest.raises(ValidationError):
        ExperimentConfig.from_dict(case.payload)


def test_direct_construction_also_validates():
    with pytest.raises(ValidationError):
        ExperimentConfig(
            n_workflows=5, budget=12, skill=math.nan, n_tasks=10, seed=1
        )
    with pytest.raises(ValidationError):
        ExperimentConfig(
            n_workflows=True, budget=12, skill=0.5, n_tasks=10, seed=1
        )


def test_explicit_allocation_accepted_when_consistent():
    config = ExperimentConfig.from_dict(
        {
            **BASE,
            "allocation_strategy": "explicit",
            "allocation": [3, 6, 0, 0, 3],
            "candidate_seed": 7,
        }
    )
    assert config.allocation == (3, 6, 0, 0, 3)
    assert ExperimentConfig.from_dict(config.to_dict()) == config


def test_candidate_seed_separates_identity_from_task_seed():
    config = ExperimentConfig.from_dict({**BASE, "seed": 101, "candidate_seed": 7})
    assert config.seed == 101
    assert config.effective_candidate_seed == 7


def test_outcome_invariants_enforced():
    good = ExperimentOutcome(
        best_single=0.54,
        portfolio_accuracy=0.90,
        oracle_accuracy=0.99,
        chance_accuracy=0.51,
        lift=8.8,
    )
    assert ExperimentOutcome.from_dict(good.to_dict()) == good
    with pytest.raises(ValidationError):  # oracle below portfolio: impossible
        ExperimentOutcome(
            best_single=0.54,
            portfolio_accuracy=0.90,
            oracle_accuracy=0.80,
            chance_accuracy=0.51,
            lift=8.8,
        )
    with pytest.raises(ValidationError):  # infinite lift not recordable
        ExperimentOutcome(
            best_single=0.54,
            portfolio_accuracy=1.0,
            oracle_accuracy=1.0,
            chance_accuracy=0.51,
            lift=float("inf"),
        )
    with pytest.raises(ValidationError):  # chance at boundary
        ExperimentOutcome(
            best_single=0.54,
            portfolio_accuracy=0.90,
            oracle_accuracy=0.99,
            chance_accuracy=1.0,
            lift=8.8,
        )


def test_canonical_json_rejects_nan_and_objects():
    assert canonical_json({"b": 1, "a": [2]}) == '{"a":[2],"b":1}'
    assert content_hash({"a": 1}) == content_hash({"a": 1})
    with pytest.raises(ValidationError):
        canonical_json({"x": float("nan")})
    with pytest.raises(ValidationError):
        canonical_json({"x": object()})


# --------------------------------------------------------------- versioning


def test_default_registries_have_demo_labels():
    prompts = default_prompt_registry()
    assert "selector-judge@v1" in prompts.labels()
    assert "selector-judge@v2" in prompts.labels()
    configs = default_config_registry()
    assert configs.get("demo-greedy@v1").seed == 7
    assert configs.get("small-golden@v1").n_workflows == 3


def test_unknown_version_fails_closed_no_latest_fallback():
    prompts = default_prompt_registry()
    with pytest.raises(UnknownVersionError):
        prompts.get("selector-judge", "v99")
    with pytest.raises(UnknownVersionError):
        prompts.get("no-such-prompt", "v1")
    with pytest.raises(UnknownVersionError):
        default_config_registry().get("demo-greedy@v99")


def test_version_label_immutable():
    registry = PromptRegistry()
    v1 = PromptTemplate(
        name="p", version="v1", template="Hi {x}", variables=("x",)
    )
    registry.register(v1)
    registry.register(v1)  # identical re-register is a no-op
    changed = PromptTemplate(
        name="p", version="v1", template="Hello {x}", variables=("x",)
    )
    with pytest.raises(VersionConflictError):
        registry.register(changed)

    configs = ConfigRegistry()
    configs.register("c@v1", ExperimentConfig.from_dict(BASE))
    with pytest.raises(VersionConflictError):
        configs.register(
            "c@v1", ExperimentConfig.from_dict({**BASE, "seed": 9})
        )


def test_prompt_render_strict():
    prompt = default_prompt_registry().get("selector-judge", "v1")
    rendered = prompt.render({"task_type": "0", "runs": "run0 signal=0.9"})
    assert "run0" in rendered
    with pytest.raises(ValidationError):  # missing variable
        prompt.render({"task_type": "0"})
    with pytest.raises(ValidationError):  # extra variable
        prompt.render({"task_type": "0", "runs": "r", "extra": "e"})
    with pytest.raises(ValidationError):  # non-string value
        prompt.render({"task_type": 0, "runs": "r"})


def test_prompt_template_declaration_must_match_placeholders():
    with pytest.raises(ValidationError):  # undeclared placeholder
        PromptTemplate(name="p", version="v1", template="Hi {x}", variables=())
    with pytest.raises(ValidationError):  # declared but unused
        PromptTemplate(
            name="p", version="v1", template="Hi", variables=("x",)
        )
    with pytest.raises(ValidationError):  # duplicate variables
        PromptTemplate(
            name="p", version="v1", template="Hi {x}", variables=("x", "x")
        )


def test_prompt_hash_binds_content():
    a = PromptTemplate(name="p", version="v1", template="Hi {x}", variables=("x",))
    b = PromptTemplate(name="p", version="v2", template="Hi {x}", variables=("x",))
    assert a.template_hash != b.template_hash
    assert a.label == "p@v1"

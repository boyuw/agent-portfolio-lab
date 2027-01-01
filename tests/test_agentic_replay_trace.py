"""Structured trace integrity + deterministic replay."""

import copy
import json

import pytest

from portfolio_lab.agentic.contracts import ExperimentConfig
from portfolio_lab.agentic.errors import (
    ReplayMismatchError,
    TraceIntegrityError,
    UnknownVersionError,
    ValidationError,
)
from portfolio_lab.agentic.runner import RunRecord, replay, run_recorded
from portfolio_lab.agentic.trace import TraceRecorder, parse_jsonl

SMALL = ExperimentConfig(
    n_workflows=3, budget=6, skill=0.8, n_tasks=200, seed=11,
    allocation_strategy="greedy",
)


# --------------------------------------------------------------------- trace


def test_trace_hash_chain_and_jsonl_round_trip():
    trace = TraceRecorder()
    trace.append("config_validated", {"config_hash": "abc"})
    trace.append("allocation_chosen", {"allocation": [3, 2, 1]})
    trace.append("result_recorded", {})
    events = parse_jsonl(trace.to_jsonl())
    assert [e.kind for e in events] == [
        "config_validated", "allocation_chosen", "result_recorded",
    ]
    assert [e.seq for e in events] == [0, 1, 2]
    assert events[0].prev_hash == "0" * 64
    assert events[1].prev_hash == events[0].event_hash
    assert trace.head_hash == events[-1].event_hash


def test_trace_rejects_unknown_kind_and_bad_payload():
    trace = TraceRecorder()
    with pytest.raises(ValidationError):
        trace.append("made_up_kind", {})
    with pytest.raises(ValidationError):
        trace.append("config_validated", {"x": float("nan")})
    with pytest.raises(ValidationError):
        trace.append("config_validated", [1, 2])


def _tampered_jsonl(mutate):
    trace = TraceRecorder()
    trace.append("config_validated", {"config_hash": "abc"})
    trace.append("allocation_chosen", {"allocation": [3, 2, 1]})
    lines = [json.loads(line) for line in trace.to_jsonl().splitlines()]
    mutate(lines)
    return "\n".join(json.dumps(line, sort_keys=True) for line in lines) + "\n"


def test_trace_tampering_detected():
    def edit_payload(lines):
        lines[1]["payload"]["allocation"] = [6, 0, 0]

    def drop_event(lines):
        lines.pop(0)

    def reorder(lines):
        lines.reverse()

    def edit_hash(lines):
        lines[0]["event_hash"] = "f" * 64

    def add_field(lines):
        lines[0]["extra"] = True

    for mutate in (edit_payload, drop_event, reorder, edit_hash, add_field):
        with pytest.raises(TraceIntegrityError):
            parse_jsonl(_tampered_jsonl(mutate))


def test_trace_parse_rejects_garbage():
    with pytest.raises(TraceIntegrityError):
        parse_jsonl("not json\n")
    with pytest.raises(TraceIntegrityError):
        parse_jsonl('{"seq": 0}\n')
    assert parse_jsonl("") == ()


def test_identical_traces_are_byte_identical():
    def build():
        trace = TraceRecorder()
        trace.append("config_validated", {"b": 1, "a": 2})
        trace.append("result_recorded", {})
        return trace.to_jsonl()

    assert build() == build()


# -------------------------------------------------------------------- replay


def test_recorded_run_replays_exactly():
    record = run_recorded(SMALL, config_label="small-golden@v1")
    assert record.allocation == (3, 2, 1)
    assert record.outcome.rounded()["portfolio_accuracy"] == 0.91
    assert record.prompt_label == "selector-judge@v1"
    outcome = replay(record)
    assert outcome.rounded() == record.outcome.rounded()


def test_record_round_trips_through_dict():
    record = run_recorded(SMALL)
    rebuilt = RunRecord.from_dict(copy.deepcopy(record.to_dict()))
    assert rebuilt == record
    replay(rebuilt)


def test_identical_runs_produce_identical_records():
    assert run_recorded(SMALL).to_dict() == run_recorded(SMALL).to_dict()


@pytest.mark.parametrize(
    "field_path",
    [
        ("config", "seed"),
        ("config", "skill"),
        ("config", "budget"),
        ("allocation", None),
        ("outcome", "portfolio_accuracy"),
        ("outcome", "lift"),
        ("prompt_label", None),
        ("trace_jsonl", None),
    ],
)
def test_single_field_tamper_detected(field_path):
    record = run_recorded(SMALL)
    data = copy.deepcopy(record.to_dict())
    top, sub = field_path
    if sub is None:
        if top == "allocation":
            data[top] = [6, 0, 0]
        elif top == "trace_jsonl":
            data[top] = data[top].replace("allocation_chosen", "result_recorded")
        else:
            data[top] = "selector-judge@v2"
    elif sub == "seed":
        data[top][sub] = 12
    elif sub == "skill":
        data[top][sub] = 0.5
    elif sub == "budget":
        data[top][sub] = 7
    else:
        data[top][sub] = 0.12345
    with pytest.raises((ReplayMismatchError, ValidationError)):
        rebuilt = RunRecord.from_dict(data)
        replay(rebuilt)


def test_unknown_prompt_version_blocks_recording():
    with pytest.raises(UnknownVersionError):
        run_recorded(SMALL, prompt_version="v99")


def test_record_trace_is_valid_and_complete():
    record = run_recorded(SMALL)
    events = parse_jsonl(record.trace_jsonl)
    assert [e.kind for e in events] == [
        "config_validated",
        "prompt_rendered",
        "allocation_chosen",
        "experiment_completed",
        "result_recorded",
    ]

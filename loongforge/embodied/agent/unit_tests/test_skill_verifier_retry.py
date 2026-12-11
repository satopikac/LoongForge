# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Verifier repair failures, usage accounting and evidence provenance."""

import json
from types import SimpleNamespace

import pytest

from loongforge.embodied.agent import run as agent_run
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import EpisodeSpec
from loongforge.embodied.agent.planners.llm import Usage
from loongforge.embodied.agent.planners.program import ProgramPlanner
from loongforge.embodied.agent.rsi import evolve, loop, skills
from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport
from loongforge.embodied.agent.rsi.experience import source_digest
from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment
from loongforge.embodied.agent.unit_tests.test_rsi import FakeSegmenter

BASELINE = "def run(api):\n    api.move(left_z=0.8, left_gripper=0.0)\n"


@pytest.fixture
def verifier_run(tmp_path, monkeypatch):
    current = loop.Loop(
        loop.build_parser().parse_args(
            [
                "--task",
                "stack_blocks",
                "--model",
                "fake",
                "--dev",
                "0",
                "--skill-verify",
                "1-5",
                "--max-asks",
                "0",
                "--rounds",
                "0",
                "--skill-library",
                str(tmp_path / "library"),
                "--seed-program",
                str(tmp_path / "seed.py"),
                "--out",
                str(tmp_path / "run"),
            ]
        )
    )
    (tmp_path / "seed.py").write_text(BASELINE)
    current.program_path(1).write_text(BASELINE)
    card = skills._card(
        {
            "name": "skill_measure_target",
            "trigger": "measure target",
            "limits": "target visible",
            "tags": "measure stack block",
            "source": "def skill_measure_target(api, succeed):\n"
            "    if succeed:\n        return 0.08\n    return None\n",
        }
    )
    state = SimpleNamespace(
        current=current,
        card=card,
        clients=[],
        proposals=[],
        runs=[],
        fail_generation=None,
        skip_discovery=False,
        discovery_error=False,
        infrastructure=False,
        mutate=False,
        first_success=False,
        repair_success=True,
    )

    def client(config):
        made = SimpleNamespace(usage=Usage(), served_model=f"served-{len(state.clients)}")
        state.clients.append(made)
        return made

    def discover(llm, *args):
        llm.usage.prompt_tokens += 11
        llm.usage.completion_tokens += 7
        llm.usage.calls += 1
        if state.discovery_error:
            raise ValueError("invalid card")
        return None if state.skip_discovery else card

    def propose(llm, *args, **kwargs):
        llm.usage.prompt_tokens += 13
        llm.usage.completion_tokens += 5
        llm.usage.calls += 1
        state.proposals.append(kwargs)
        if len(state.proposals) == state.fail_generation:
            raise evolve.EvolveError("repair endpoint unavailable")
        succeeds = state.first_success if len(state.proposals) == 1 else state.repair_success
        driver = "def run(api):\n    skill_measure_target(api, " + repr(succeeds) + ")\n"
        driver += "    api.move(left_z=0.8, left_gripper=0.0)\n"
        source, used = skills.compose(driver, [card])
        return evolve.Proposal(source, "verify", "prompt", "reply", driver=driver, skill_ids=used)

    def episodes(program, layouts, output, attempt, cap=0, *, no_help=False, device_id=None):
        state.runs.append((output.name, attempt, list(layouts), no_help))
        for layout in layouts:
            directory = output / current.args.suite / current.args.task / f"init{layout}"
            if agent_run._already_done(directory):
                continue
            recorder = Recorder(directory)
            if state.infrastructure and output.name == "attempt2" and layout == 2 and attempt == 0:
                recorder.result({"success": False, "end_reason": "error", "steps": 0})
                continue
            result = ProgramPlanner(str(program), segmenter=FakeSegmenter()).run(
                FakeBimanualEmbodiment(),
                EpisodeSpec(current.args.suite, current.args.task, layout),
                recorder,
            )
            recorder.result(result.to_dict())
        if state.mutate and output.name == "attempt2":
            program.write_text(program.read_text() + "# changed during evaluation\n")

    monkeypatch.setattr(loop, "LLMClient", client)
    monkeypatch.setattr(skills, "discover", discover)
    monkeypatch.setattr(evolve, "propose", propose)
    monkeypatch.setattr(current, "_run_episodes", episodes)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    state.report = VersionReport(
        1,
        [
            EpisodeReport(
                0,
                True,
                "success",
                1.0,
                steps=10,
                record={"program_sha": source_digest(BASELINE)[:12]},
            )
        ],
    )
    return state


def test_repaired_verifier_retries_infrastructure_and_publishes_final_evidence(verifier_run):
    state = verifier_run
    state.infrastructure = True
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == "published"
    assert [(entry[0], entry[1]) for entry in state.runs] == [
        ("skill_verification", 0),
        ("attempt2", 0),
        ("attempt2", 1),
    ]
    assert all(entry[3] for entry in state.runs)
    assert [item["status"] for item in result["attempts"]] == ["verified", "verified"]
    assert result["evidence_dir"].endswith("skill_verification/attempt2")
    entry = json.loads(next(state.current.skill_library.directory.glob("*.json")).read_text())
    assert entry["origin"]["evidence_dir"] == result["evidence_dir"]
    assert entry["exposure"] == {"stack_blocks": [0, 1, 2, 3, 4, 5]}
    assert state.current.skill_tokens == {"prompt_tokens": 37, "completion_tokens": 17, "calls": 3}
    assert state.current.served == {"served-0", "served-1", "served-2"}
    feedback = state.proposals[1]["experience_text"]
    assert '"outcome": "failed"' in feedback
    assert state.proposals[1]["best_report"].successes == 5


@pytest.mark.parametrize("generation", [1, 2])
def test_generation_failure_returns_status_and_preserves_usage(verifier_run, generation):
    state = verifier_run
    state.fail_generation = generation
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == "proposal_failed"
    assert "endpoint unavailable" in result["reason"]
    assert len(state.proposals) == generation
    assert state.current.skill_tokens == {
        "prompt_tokens": 11 + generation * 13,
        "completion_tokens": 7 + generation * 5,
        "calls": 1 + generation,
    }
    assert state.current.served == {f"served-{index}" for index in range(generation + 1)}
    assert not list(state.current.skill_library.directory.glob("*.json"))


@pytest.mark.parametrize("discovery_error", [False, True])
def test_discovery_skip_or_failure_counts_model_usage(verifier_run, discovery_error):
    state = verifier_run
    state.skip_discovery = True
    state.discovery_error = discovery_error
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == ("proposal_failed" if discovery_error else "skipped")
    assert state.current.skill_tokens == {"prompt_tokens": 11, "completion_tokens": 7, "calls": 1}
    assert state.current.served == {"served-0"}
    assert state.proposals == []


def test_repaired_source_mutation_voids_evidence(verifier_run):
    state = verifier_run
    state.mutate = True
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == "void"
    assert "source changed" in result["reason"]
    assert not list(state.current.skill_library.directory.glob("*.json"))


def test_failed_repair_retains_both_attempt_reports(verifier_run):
    state = verifier_run
    state.repair_success = False
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == "verified"
    assert result["publication"] == "skipped"
    assert len(state.proposals) == 2
    assert [item["status"] for item in result["attempts"]] == ["verified", "verified"]
    assert not list(state.current.skill_library.directory.glob("*.json"))


def test_first_verifier_success_uses_one_driver(verifier_run):
    state = verifier_run
    state.first_success = True
    result = state.current._discover_skill(1, state.report)
    assert result["status"] == "published"
    assert len(state.proposals) == 1
    assert state.current.skill_tokens["calls"] == 2
    assert result["evidence_dir"].endswith("skill_verification")


def test_full_loop_writes_summary_after_repair_generation_failure(verifier_run):
    state = verifier_run
    state.fail_generation = 2
    summary = state.current.run()
    assert summary["skills"]["discovery"]["status"] == "proposal_failed"
    assert summary["skills"]["llm"]["calls"] == 3
    assert summary["served_models"] == ["served-0", "served-1", "served-2"]
    saved = json.loads((state.current.out / "summary.json").read_text())
    assert saved["skills"]["discovery"] == summary["skills"]["discovery"]
    final_report = json.loads((state.current.out / "skill_verification/verification_report.json").read_text())
    assert final_report["attempts"][0]["status"] == "verified"

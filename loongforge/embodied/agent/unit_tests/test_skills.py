# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Skill discovery, actual ProgramPlanner use, and publication evidence."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from loongforge.embodied.agent.core.types import EpisodeSpec
from loongforge.embodied.agent.rsi import evolve, skills
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM
from loongforge.embodied.agent.unit_tests.test_rsi import _run_program


def card():
    return skills._card(
        {
            "name": "skill_move_to_target",
            "trigger": "move to an observed arm target",
            "limits": "bimanual robot, target in workspace",
            "tags": "move grasp stack bowl block",
            "source": "def skill_move_to_target(api, arm, x, y, z):\n"
            "    return api.move({arm + '_x': x, arm + '_y': y, arm + '_z': z, arm + '_gripper': 0.0})\n",
        }
    )


def evidence(tmp_path, item=None):
    item = item or card()
    driver = "def run(api):\n    skill_move_to_target(api, 'left', -0.2, -0.2, 0.8)\n"
    source, used = skills.compose(driver, [item])
    assert used == [item["id"]]
    for layout in (2, 3, 4, 5, 6):
        result, recorder = _run_program(tmp_path / f"init{layout}", source)
        result.spec = EpisodeSpec("robodojo", "stack_bowls", layout)
        recorder.result(result.to_dict())
    # _run_program nests the episode artifact by design.
    from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport

    report = VersionReport(1, [])
    for layout in (2, 3, 4, 5, 6):
        directory = tmp_path / f"init{layout}" / "episode"
        data = json.loads((directory / "result.json").read_text())
        report.episodes.append(
            EpisodeReport(
                layout,
                data["success"],
                data["end_reason"],
                data["score"],
                steps=data["steps"],
                stdout=(directory / "program_stdout.txt").read_text(),
                directory=directory,
                record=data,
            )
        )
    return source, report


def test_discovery_and_real_program_execution(tmp_path):
    item = card()
    source, report = evidence(tmp_path)
    assert report.successes == 5
    assert skills.verification_problem(report, [2, 3, 4, 5, 6], source, item["id"]) is None
    llm = ScriptedLLM([{"content": json.dumps({key: item[key] for key in skills.FIELDS})}])
    found = skills.discover(llm, "stack_bowls", source, report, "current api contract")
    assert found == item
    assert "current api contract" in llm.sent[0][0]["content"]


def test_verification_assessment_uses_four_of_five_and_separates_skill_quality(tmp_path):
    item = card()
    source, report = evidence(tmp_path / "assessment")

    report.episodes[0].success = False
    report.episodes[0].end_reason = "task_failed"
    assessment = skills.verification_assessment(report, [2, 3, 4, 5, 6], source, item["id"])
    assert assessment["verdict"] == "verified"
    assert assessment["passes"] == 4
    assert assessment["skill"]["disposition"] == "sound"

    report.episodes[1].success = False
    report.episodes[1].steps = 0
    assessment = skills.verification_assessment(report, [2, 3, 4, 5, 6], source, item["id"])
    assert assessment["verdict"] == "refuted"
    assert assessment["passes"] == 3

    source, report = evidence(tmp_path / "untested")
    for episode in report.episodes:
        episode.record["skill_calls"] = []
    assessment = skills.verification_assessment(report, [2, 3, 4, 5, 6], source, item["id"])
    assert assessment["verdict"] == "verified"
    assert assessment["skill"]["disposition"] == "untested"

    source, report = evidence(tmp_path / "defective")
    report.episodes[0].record["skill_calls"][0]["outcome"] = "failed"
    assessment = skills.verification_assessment(report, [2, 3, 4, 5, 6], source, item["id"])
    assert assessment["verdict"] == "verified"
    assert assessment["skill"]["disposition"] == "defective"


def test_cross_task_library_and_concurrent_publication(tmp_path):
    source, report = evidence(tmp_path / "runs")
    library = skills.SkillLibrary(tmp_path / "shared", {"robot": "arx", "depth": False})

    def publish(_):
        library.publish(
            card(), report, [2, 3, 4, 5, 6], source, origin={"task": "stack_bowls"}, exposure={"stack_bowls": [0, 2, 3]}
        )

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(publish, range(8)))
    assert len(list(library.directory.glob("*.json"))) == 1
    found = library.retrieve("stack block", task="stack_blocks", reserved=[2, 3], limit=3)
    assert len(found) == 1
    assert library.retrieve("observed target", task="another", reserved=[], limit=3)
    assert library.retrieve("stack bowl", task="stack_bowls", reserved=[2], limit=3) == []
    assert library.retrieve("unrelated", task="another", reserved=[], limit=3) == []
    assert library.retrieve("stack", task="another", reserved=[], limit=0) == []
    assert (
        skills.SkillLibrary(library.directory, {"robot": "different"}).retrieve(
            "stack",
            task="another",
            reserved=[],
            limit=3,
        )
        == []
    )
    path = next(library.directory.glob("*.json"))
    path.write_text(path.read_text().replace("move to an observed", "tampered"))
    assert library.retrieve("stack", task="another", reserved=[], limit=3) == []


@pytest.mark.parametrize("kind", ["missing", "not_used", "wrong_hash", "helped", "partial", "snapshot"])
def test_failed_or_unexercised_helper_is_not_publishable(tmp_path, kind):
    source, report = evidence(tmp_path / "runs")
    if kind == "missing":
        report.episodes[0].end_reason = "error"
    elif kind == "not_used":
        report.episodes[0].record["skill_calls"] = []
    elif kind == "wrong_hash":
        report.episodes[0].record["program_sha"] = "old"
    elif kind == "helped":
        report.episodes[0].help_calls = 1
    elif kind == "partial":
        report.episodes.pop()
    else:
        (report.episodes[0].directory / "program.py").write_text("changed")
    library = skills.SkillLibrary(tmp_path / "shared", {})
    with pytest.raises(ValueError):
        library.publish(card(), report, [2, 3, 4, 5, 6], source, origin={}, exposure={})
    assert not list(library.directory.glob("*.json"))


def test_generation_bundles_helpers_and_repairs_shadowing():
    item = card()
    driver = "def run(api):\n    skill_move_to_target(api, 'right', 0.25, -0.2, 0.9)\n"
    llm = ScriptedLLM(
        [
            {"content": "```python\ndef skill_move_to_target(api):\n    pass\ndef run(api):\n    pass\n```"},
            {"content": "```python\n" + driver + "```"},
        ]
    )
    result = evolve.propose(
        llm, "stack_blocks", with_images=False, skill_cards=[item], verify_skill=True, retry_wait_s=0
    )
    assert result.driver == driver and result.skill_ids == [item["id"]]
    assert skills.MARKER in result.source and "PROGRAM HELPERS" in result.prompt_text
    assert len(llm.sent) == 2


def test_program_entry_point_loads_and_executes_catalog_helper(tmp_path):
    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.planners.program import ProgramPlanner
    from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment

    source, report = evidence(tmp_path / "evidence")
    library = skills.SkillLibrary(tmp_path / "shared", {})
    library.publish(card(), report, [2, 3, 4, 5, 6], source, origin={}, exposure={"stack_bowls": [0, 2, 3]})
    driver = tmp_path / "driver.py"
    driver.write_text("def run(api):\n    skill_move_to_target(api, 'left', -0.2, -0.2, 0.8)\n")
    planner = ProgramPlanner(str(driver), skill_library=library)
    recorder = Recorder(tmp_path / "consumer")
    result = planner.run(FakeBimanualEmbodiment(), EpisodeSpec("robodojo", "stack_blocks", 0), recorder)
    assert result.success and result.extra["skills"] == [card()["id"]]
    assert skills.MARKER in (recorder.dir / "program_stdout.txt").read_text()
    assert skills.source_digest((recorder.dir / "program.py").read_text())[:12] == result.extra["program_sha"]


def test_invalid_driver_with_library_is_a_program_error(tmp_path):
    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.planners.program import ProgramPlanner
    from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment

    driver = tmp_path / "driver.py"
    driver.write_text("def run(api)\n    pass\n")
    library = skills.SkillLibrary(tmp_path / "library", {})
    planner = ProgramPlanner(str(driver), skill_library=library)
    recorder = Recorder(tmp_path / "consumer")
    result = planner.run(FakeBimanualEmbodiment(), EpisodeSpec("robodojo", "stack_blocks", 0), recorder)
    assert result.end_reason == "program_error" and "SyntaxError" in result.error
    assert (recorder.dir / "program.py").read_text() == driver.read_text()


def test_loop_proposes_bundles_verifies_and_publishes(tmp_path, monkeypatch):
    from loongforge.embodied.agent.rsi import loop
    from loongforge.embodied.agent.unit_tests.test_rsi import FakeSegmenter
    from loongforge.embodied.agent.planners.program import ProgramPlanner
    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment

    baseline = "def run(api):\n    api.move(left_z=0.8, left_gripper=0.0)\n"
    driver = "def run(api):\n    skill_move_to_target(api, 'left', -0.2, -0.2, 0.8)\n"
    item = card()
    replies = [
        {"content": "```python\n" + baseline + "```"},
        {"content": json.dumps({key: item[key] for key in skills.FIELDS})},
        {"content": "```python\n" + driver + "```"},
        {"content": "```python\n" + driver + "```"},
    ]
    llm = ScriptedLLM(replies)
    llm.served_model = "scripted"
    monkeypatch.setattr(loop, "LLMClient", lambda cfg: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def run_episodes(self, program, layouts, output, attempt, cap=0, no_help=False, device_id=None):
        for layout in layouts:
            recorder = Recorder(output / self.args.suite / self.args.task / f"init{layout}")
            planner = ProgramPlanner(str(program), segmenter=FakeSegmenter())
            result = planner.run(
                FakeBimanualEmbodiment(), EpisodeSpec(self.args.suite, self.args.task, layout), recorder
            )
            recorder.result(result.to_dict())

    monkeypatch.setattr(loop.Loop, "_run_episodes", run_episodes)
    common = [
        "--model",
        "scripted",
        "--dev",
        "0",
        "--rounds",
        "0",
        "--max-asks",
        "0",
        "--skill-library",
        str(tmp_path / "library"),
    ]
    first = loop.Loop(
        loop.build_parser().parse_args(
            common + ["--task", "stack_bowls", "--skill-verify", "2-6", "--out", str(tmp_path / "first")]
        )
    )
    summary = first.run()
    assert summary["skills"]["discovery"]["status"] == "published"
    assert not summary["skills"]["retrieved"]
    assert (first.out / "skill_verification" / "verification_report.json").exists()
    second = loop.Loop(
        loop.build_parser().parse_args(common + ["--task", "stack_blocks", "--out", str(tmp_path / "second")])
    )
    summary = second.run()
    assert summary["skills"]["bundled_by_version"] == {"1": [item["id"]]}
    assert summary["best_dev"]["successes"] == 1
    assert "PROGRAM HELPERS" in (second.out / "evolve" / "v001_prompt.txt").read_text()


@pytest.mark.parametrize(
    "source",
    [
        "def skill_move_to_target(api):\n    return missing_helper()\n",
        "def skill_move_to_target(api):\n    return api.ask('what?')\n",
        "def skill_move_to_target(api, p=side_effect()):\n    return p\n",
    ],
)
def test_invalid_helpers_are_rejected(source):
    with pytest.raises((ValueError, TypeError)):
        skills._card({**card(), "source": source})


def test_runtime_composition_is_idempotent_and_respects_existing_definitions():
    source = "def run(api):\n    skill_move_to_target(api, 'left', 0, 0, 0.8)\n"
    bundled, _ = skills.compose(source, [card()])
    assert skills.compose(bundled, [card()], strict=False) == (bundled, [])
    own = "def skill_move_to_target(api):\n    return True\ndef run(api):\n    pass\n"
    assert skills.compose(own, [card()], strict=False) == (own, [])


def test_failed_helper_caught_by_driver_cannot_be_published(tmp_path):
    from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport

    item = skills._card(
        {**card(), "source": "def skill_move_to_target(api):\n    raise RuntimeError('failed grasp')\n"}
    )
    driver = (
        "def run(api):\n    try:\n        skill_move_to_target(api)\n"
        "    except RuntimeError:\n        pass\n    api.move(left_z=0.8, left_gripper=0.0)\n"
    )
    source, _ = skills.compose(driver, [item])
    report = VersionReport(0, [])
    for layout in (2, 3, 4, 5, 6):
        result, recorder = _run_program(tmp_path / str(layout), source)
        assert result.success and result.extra["skill_calls"][0]["outcome"] == "error"
        report.episodes.append(
            EpisodeReport(
                layout,
                True,
                "success",
                1.0,
                steps=result.steps,
                directory=recorder.dir,
                stdout=(recorder.dir / "program_stdout.txt").read_text(),
                record=result.to_dict(),
            )
        )
    with pytest.raises(ValueError, match="postcondition"):
        skills.SkillLibrary(tmp_path / "shared", {}).publish(item, report, [2, 3, 4, 5, 6], source, origin={}, exposure={})


def test_published_card_must_match_executed_helper(tmp_path):
    source, report = evidence(tmp_path / "evidence")
    changed = skills._card({**card(), "source": card()["source"].replace("0.0", "1.0")})
    with pytest.raises(ValueError, match="marker|differs"):
        skills.SkillLibrary(tmp_path / "shared", {}).publish(changed, report, [2, 3, 4, 5, 6], source, origin={}, exposure={})

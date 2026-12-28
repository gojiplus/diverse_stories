"""No network access or model credentials needed."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import diverse_stories as stories
import experiment_common as common
import run_all_experiments as runner
from story_io import chunk_story, response_text, save_adaptation


def completion(text, reason="stop", refusal=None):
    message = SimpleNamespace(content=text, refusal=refusal)
    choice = SimpleNamespace(message=message, finish_reason=reason)
    return SimpleNamespace(choices=[choice])


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 7])
def test_bound_preserves_word_sequence(limit):
    original = "A b c d e f g, h.\n\ni j\n\n k\n\nl m n o p"
    chunks = chunk_story(original, limit)
    assert " ".join(chunks).split() == original.split()
    assert all(0 < len(c.split()) <= limit for c in chunks)
    assert chunk_story("a\n\nb", 2) == ["a\n\nb"]


@pytest.mark.parametrize(
    "response",
    [
        completion(None),
        completion("  "),
        completion("unfinished", "length"),
        completion("refusal text", refusal="no"),
        completion("filtered", "content_filter"),
        SimpleNamespace(choices=[]),
    ],
)
def test_invalid_response(response):
    with pytest.raises(ValueError):
        response_text(response)


def test_shrink_on_overflow_and_stop_at_one_word(monkeypatch):
    class Overflow(Exception):
        pass

    create = Mock(side_effect=Overflow("maximum context length"))
    monkeypatch.setattr(stories.openai, "BadRequestError", Overflow)
    monkeypatch.setattr(
        stories.openai,
        "chat",
        SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    with pytest.raises(Overflow):
        stories.rewrite_chunk_with_ai("a b c d", "rewrite")
    sent = [
        call.kwargs["messages"][1]["content"].split("Original text:\n")[-1]
        for call in create.call_args_list
    ]
    assert sent == ["a b c d", "a b", "a"]
    create.side_effect = [
        Overflow("maximum context length"),
        completion("A"),
        completion("B"),
    ]
    assert stories.rewrite_chunk_with_ai("a b", "rewrite") == "A\n\nB"


def test_interactive_does_not_copy_failed_chunk(monkeypatch, tmp_path):
    source = tmp_path / "story.txt"
    source.write_text("a " * 4001, encoding="utf-8")
    monkeypatch.setattr(
        stories,
        "rewrite_chunk_with_ai",
        Mock(side_effect=["A", RuntimeError("offline")]),
    )
    with pytest.raises(RuntimeError, match="offline"):
        stories.process_story(source, "a", "b", "setting", "culture")
    assert not (tmp_path / "story.adapted.txt").exists()


def test_atomic_path_for_sources_without_txt_suffix(tmp_path):
    directory = tmp_path / "folder.txt"
    directory.mkdir()
    original = directory / "introduction"
    original.write_text("initial", encoding="utf-8")
    output = save_adaptation(original, "changed", "batch")
    assert original.read_text() == "initial"
    assert output.parent == directory and output.read_text() == "changed"


class OfflineClient:
    def __init__(self, mode):
        self.mode = mode
        self.chat = self.completions = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def create(self, *, messages, stream, **kwargs):
        source = messages[-1]["content"].split("Original text:\n")[-1]
        first = source.startswith("first")
        if first:
            await asyncio.sleep(0.005)
        if self.mode == "error" or (self.mode == "partial" and not first):
            raise RuntimeError("offline failure")
        text = "First rewritten" if first else "Last rewritten"
        if self.mode == "unchanged":
            text = source
        elif self.mode == "empty":
            text = " "
        reason = "length" if self.mode == "truncated" else "stop"
        if stream:
            return self.events(text, reason)
        return completion(text, reason)

    async def events(self, text, reason):
        delta = SimpleNamespace(content=text)
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=None)]
        )
        if self.mode != "dropped":
            delta = SimpleNamespace(content=None)
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason=reason)]
            )
            yield SimpleNamespace(choices=[])


def run_offline(monkeypatch, tmp_path, method, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(common.openai, "AsyncOpenAI", lambda: OfflineClient(mode))
    source = tmp_path / "example.txt"
    source.write_text("first " * 3000 + "\n\nlast", encoding="utf-8")
    return asyncio.run(
        common.run_trial(method, source, "a", "b", "context", max_concurrent=2)
    )


def last_record(tmp_path):
    data = (tmp_path / "experiment_results.jsonl").read_text(encoding="utf-8")
    return json.loads(data.splitlines()[-1])


@pytest.mark.parametrize("method", [method for method, _ in runner.EXPERIMENTS])
@pytest.mark.parametrize("mode", ["error", "empty", "truncated", "unchanged"])
def test_failure_has_no_output_or_timing(monkeypatch, tmp_path, method, mode):
    with pytest.raises((ValueError, RuntimeError)):
        run_offline(monkeypatch, tmp_path, method, mode)
    row = last_record(tmp_path)
    assert row["success"] is False
    assert "elapsed_seconds" not in row and "output" not in row
    if mode != "unchanged":
        assert row["failed_chunks"] == row["chunks"] > 0
    assert not list(tmp_path.glob("*.adapted*.txt"))


@pytest.mark.parametrize("method", ["streaming", "hybrid"])
def test_stream_requires_terminal_choice(monkeypatch, tmp_path, method):
    with pytest.raises(RuntimeError, match="2 of 2"):
        run_offline(monkeypatch, tmp_path, method, "dropped")


@pytest.mark.parametrize(
    "method", ["async", "hybrid", "streaming", "optimized", "batch"]
)
def test_order_and_last_good_output(monkeypatch, tmp_path, method):
    result, _ = run_offline(monkeypatch, tmp_path, method, "success")
    expected = "First rewritten"
    if method != "batch":
        expected += "\n\nLast rewritten"
    assert result == expected
    row = last_record(tmp_path)
    assert row["success"] and row["elapsed_seconds"] >= 0
    output = Path(row["output"])
    with pytest.raises(RuntimeError):
        run_offline(
            monkeypatch, tmp_path, method, "partial" if method != "batch" else "error"
        )
    assert last_record(tmp_path)["failed_chunks"] == 1
    assert output.read_text(encoding="utf-8") == expected


def test_real_child_failure_reaches_runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "openai.py").write_text(
        """class AsyncOpenAI:
    async def __aenter__(self):
        self.chat = self.completions = self
        return self
    async def __aexit__(self, *args):
        pass
    async def create(self, **kwargs):
        raise RuntimeError("forced offline failure")
""",
        encoding="utf-8",
    )
    story = tmp_path / "probe.txt"
    story.write_text("word " * 3000 + "\n\nlast", encoding="utf-8")
    config = dict(file=str(story), old_name="A", new_name="B", background="test")
    assert not runner.run_experiment(
        "async", runner.ROOT / "experiment_async.py", config
    )
    assert last_record(tmp_path)["failed_chunks"] == 2
    assert not (tmp_path / "probe.adapted_async.txt").exists()
    unrelated = tmp_path / "noop.py"
    unrelated.write_text("pass", encoding="utf-8")
    assert not runner.run_experiment("async", unrelated, config)


def test_inputs_exist_and_dry_run_is_offline(monkeypatch):
    monkeypatch.setattr(runner.sys, "argv", ["run_all_experiments.py"])
    monkeypatch.setattr(runner, "run_experiment", Mock(side_effect=AssertionError))
    assert runner.main() == 0


@pytest.mark.parametrize("method", ["optimized", "streaming"])
def test_sdk_parses_wire_responses_without_a_network(monkeypatch, tmp_path, method):
    import httpx2

    def respond(request):
        payload = json.loads(request.content)
        response = {"id": "offline", "model": payload["model"], "created": 1}
        if payload["stream"]:
            response["object"] = "chat.completion.chunk"
            events = []
            for delta, reason in [({"content": "Rewritten"}, None), ({}, "stop")]:
                choice = {"index": 0, "delta": delta, "finish_reason": reason}
                events.append("data: " + json.dumps({**response, "choices": [choice]}))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="\n\n".join(events) + "\n\ndata: [DONE]\n\n",
            )
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": "Rewritten"},
            "finish_reason": "stop",
        }
        response.update(object="chat.completion", choices=[choice])
        return httpx2.Response(200, json=response)

    monkeypatch.chdir(tmp_path)
    constructor = common.openai.AsyncOpenAI

    def offline():
        return constructor(
            api_key="offline",
            base_url="https://offline.invalid/v1",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        )

    monkeypatch.setattr(common.openai, "AsyncOpenAI", offline)
    source = tmp_path / "example.txt"
    source.write_text("Story", encoding="utf-8")
    result, _ = asyncio.run(common.run_trial(method, source, "a", "b", "context"))
    assert result == "Rewritten"


def test_master_reports_failure_after_other_trials_succeed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    answers = [True] * (len(runner.TEST_STORIES) * len(runner.EXPERIMENTS))
    answers[1] = False
    monkeypatch.setattr(runner.sys, "argv", ["run_all_experiments.py", "--run"])
    monkeypatch.setattr(runner, "run_experiment", Mock(side_effect=answers))
    assert runner.main() == 1
    assert [
        r["success"]
        for r in json.loads((tmp_path / "experiment_summary.json").read_text())
    ] == answers


@pytest.mark.parametrize(("method", "script"), runner.EXPERIMENTS)
def test_child_success_requires_current_record_and_output(
    tmp_path, monkeypatch, method, script
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "openai.py").write_text(
        """from types import SimpleNamespace as NS
class AsyncOpenAI:
    async def __aenter__(self):
        self.chat = self.completions = self
        return self
    async def __aexit__(self, *args):
        pass
    async def create(self, stream, **kwargs):
        content = NS(content="Nayna ran.")
        choice = NS(message=content, delta=content, finish_reason="stop")
        answer = NS(choices=[choice])
        async def events():
            yield answer
        return events() if stream else answer
""",
        encoding="utf-8",
    )
    source = tmp_path / "sample"
    source.write_text("Alice ran.", encoding="utf-8")
    config = dict(
        file=str(source), old_name="Alice", new_name="Nayna", background="test"
    )
    assert runner.run_experiment(method, runner.ROOT / script, config)
    assert last_record(tmp_path)["success"] is True
    assert Path(last_record(tmp_path)["output"]).read_text() == "Nayna ran."
    assert source.read_text() == "Alice ran."


def test_single_oversized_paragraph_terminates_on_context_error(monkeypatch):
    class Overflow(Exception):
        code = "context_length_exceeded"

    sizes = []

    def reject(**params):
        sizes.append(
            len(params["messages"][1]["content"].split("Original text:\n")[-1].split())
        )
        raise Overflow

    monkeypatch.setattr(stories.openai, "BadRequestError", Overflow)
    monkeypatch.setattr(
        stories.openai,
        "chat",
        SimpleNamespace(completions=SimpleNamespace(create=reject)),
    )
    with pytest.raises(Overflow):
        stories.rewrite_chunk_with_ai("word " * 2000, "rewrite")
    assert sizes == [2000, 1000, 500, 250, 125, 62, 31, 15, 7, 3, 1]


def test_prior_log_damage_does_not_mask_current_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "experiment_results.jsonl"
    log.write_text('\n{"interrupted":', encoding="utf-8")
    result = tmp_path / "result.txt"
    result.write_text("Complete.", encoding="utf-8")
    config = dict(file="probe", old_name="A", new_name="B", background="test")
    monkeypatch.setattr(runner, "uuid4", lambda: SimpleNamespace(hex="new"))
    child = tmp_path / "success.py"
    row = dict(
        trial_id="new",
        story="probe",
        method="async",
        chunks=1,
        failed_chunks=0,
        success=True,
        output=str(result),
    )
    child.write_text(
        "from story_io import append_record\n"
        f'append_record("experiment_results.jsonl", {row!r})\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(runner.ROOT))
    assert runner.run_experiment("async", child, config)
    assert last_record(tmp_path) == row


@pytest.mark.parametrize("output", ["", "."])
def test_directory_is_not_an_output(tmp_path, monkeypatch, output):
    monkeypatch.chdir(tmp_path)
    config = dict(file="probe", old_name="A", new_name="B", background="test")
    row = dict(
        trial_id="new",
        story="probe",
        method="async",
        chunks=1,
        failed_chunks=0,
        success=True,
        output=output,
    )
    monkeypatch.setattr(runner, "uuid4", lambda: SimpleNamespace(hex="new"))

    def report(*args, **kwargs):
        Path("experiment_results.jsonl").write_text(json.dumps(row), encoding="utf-8")

    monkeypatch.setattr(runner.subprocess, "run", report)
    assert not runner.run_experiment("async", "script.py", config)


def test_input_log_is_valid_json_lines_and_ignores_invalid_fields(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    for name in ["Nayna", "नयना"]:
        stories.save_user_input("story.txt", "Alice", name, "Mumbai", "a festival")
    with pytest.raises(ValueError):
        stories.save_user_input("story.txt", "Alice", "  ", "Mumbai", "a festival")
    rows = Path("story_user_input.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["new_name"] for line in rows] == ["Nayna", "नयना"]
    assert not Path("story_user_input.json").exists()

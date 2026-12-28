"""A model server short on memory answers 503 ``memory_pressure`` to requests that carry a picture and
still serves text. The turn must go on without the picture instead of resending it until the run dies.
Real ``AIAgent`` against a loopback provider that refuses by what the request carries."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text, ToolCall, write_hermes_home

PLACEHOLDER = "[picture not shown: the model server was short on memory]"


def _refusal(kind="memory_pressure"):
    return Raw(json.dumps({"error": {
        "message": "server under unified-memory pressure (protect, 3491 MiB available); retry shortly",
        "type": kind, "param": None, "code": 503}}), status=503)


def _pictures(body):
    return sum(p.get("type") == "image_url" for m in body["messages"] if isinstance(m["content"], list) for p in m["content"])


def _png(path, color):
    from PIL import Image
    Image.new("RGB", (64, 64), color).save(path)
    return str(path)


def _run(tmp_path, monkeypatch, refuse, steps, *, message="hello", vision=True, cycles=0, max_retries=3):
    """Run one turn. ``refuse(body, n)`` answers the n-th request or returns None to serve the next step."""
    from run_agent import AIAgent

    steps, seen = list(steps), []

    def respond(record):
        seen.append(record["body"])
        return refuse(record["body"], len(seen)) or steps.pop(0)

    with FakeLLMServer(respond) as srv:
        home = write_hermes_home(tmp_path / ".hermes", srv.base_url)
        config = home / "config.yaml"
        config.write_text(config.read_text().replace(
            "api_max_retries: 1", f"api_max_retries: {max_retries}\n  auto_recovery_cycles: {cycles}",
        ).replace("  context_length:", f"  supports_vision: {str(vision).lower()}\n  context_length:"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=srv.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["vision"])
        with (patch("agent.retry_utils.jittered_backoff", return_value=0.0),
              patch("agent.turn_recovery_autorecover.ladder_wait_seconds", return_value=0.0)):
            result = agent.run_conversation(message)
    return result, seen


def _look(path):
    return ToolCall("vision_analyze", {"image_url": path, "question": "what is it?"})


def _refuse_pictures(body, _n):
    return _refusal() if _pictures(body) else None


@pytest.mark.parametrize("max_retries", [1, 3])
def test_refused_picture_becomes_a_note_for_the_rest_of_the_turn(tmp_path, monkeypatch, max_retries):
    a, b = _png(tmp_path / "a.png", "red"), _png(tmp_path / "b.png", "blue")
    result, seen = _run(tmp_path, monkeypatch, _refuse_pictures, [_look(a), _look(b), Text("I did not look")],
                        max_retries=max_retries)

    assert result["final_response"] == "I did not look" and not result.get("failed")
    assert json.dumps(seen[-1]).count(PLACEHOLDER) == 2
    # The first picture is not sent again once refused: the second look goes out with one picture.
    assert max(_pictures(body) for body in seen) == 1
    # Only the outgoing copy changes; the transcript keeps both pictures.
    assert json.dumps(result["messages"]).count("data:image/") == 2


def test_only_the_newest_picture_is_dropped(tmp_path, monkeypatch):
    a, b = _png(tmp_path / "a.png", "red"), _png(tmp_path / "b.png", "blue")
    result, seen = _run(tmp_path, monkeypatch, lambda body, _n: _refusal() if _pictures(body) > 1 else None,
                        [_look(a), _look(b), Text("done")])

    assert result["final_response"] == "done"
    tools = [json.dumps(m["content"]) for m in seen[-1]["messages"] if m["role"] == "tool"]
    assert "data:image/" in tools[0] and PLACEHOLDER not in tools[0]
    assert PLACEHOLDER in tools[1] and "data:image/" not in tools[1]


def test_every_picture_goes_when_the_server_refuses_them_all(tmp_path, monkeypatch):
    """Two pictures were accepted before memory ran short: they are dropped newest first, then the turn ends."""
    a, b = _png(tmp_path / "a.png", "red"), _png(tmp_path / "b.png", "blue")
    result, seen = _run(tmp_path, monkeypatch, lambda body, n: _refusal() if n > 2 and _pictures(body) else None,
                        [_look(a), _look(b), Text("done")])

    assert result["final_response"] == "done"
    assert json.dumps(seen[-1]).count(PLACEHOLDER) == 2


def test_picture_accepted_on_the_quick_retry_is_kept(tmp_path, monkeypatch):
    refused = []

    def refuse_once(body, _n):
        # One failed attempt is two requests: the stream and the client's non-streaming probe.
        if _pictures(body) and len(refused) < 2:
            refused.append(body)
            return _refusal()
        return None

    result, seen = _run(tmp_path, monkeypatch, refuse_once, [_look(_png(tmp_path / "a.png", "red")), Text("red")])

    assert result["final_response"] == "red" and len(refused) == 2
    assert _pictures(seen[-1]) == 1 and PLACEHOLDER not in json.dumps(seen[-1])


def _attachment(tmp_path):
    with open(_png(tmp_path / "a.png", "red"), "rb") as fh:
        url = "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    return [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": url}}]


def test_attached_picture_is_dropped_too(tmp_path, monkeypatch):
    result, seen = _run(tmp_path, monkeypatch, _refuse_pictures, [Text("cannot see it")], message=_attachment(tmp_path))

    assert result["final_response"] == "cannot see it"
    assert PLACEHOLDER in json.dumps(seen[-1]) and "what is this?" in json.dumps(seen[-1])


def test_non_vision_model_keeps_the_ordinary_retries(tmp_path, monkeypatch):
    """Its attachment was already described as text, so the refused request carried no picture."""
    result, seen = _run(tmp_path, monkeypatch, lambda _b, _n: _refusal(), [], message=_attachment(tmp_path), vision=False)

    assert result["failed"]
    assert not any(_pictures(body) for body in seen) and PLACEHOLDER not in json.dumps(seen)


def test_refusal_ends_with_the_turn_and_the_route():
    from agent.compaction.media import refuse_newest_image, replace_refused_images

    agent = SimpleNamespace(provider="custom", base_url="http://a/v1", model="m", session_id="", _current_turn_id="t1",
                            _model_supports_vision=lambda: True)

    def request():
        return [{"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]

    def sent():
        messages = request()
        replace_refused_images(agent, messages)
        return messages

    assert refuse_newest_image(agent, request()) is True
    assert PLACEHOLDER in str(sent())
    agent.model = "fallback"
    assert sent() == request()
    agent.model, agent._current_turn_id = "m", "t2"
    assert sent() == request()


@pytest.mark.parametrize("kind,with_picture", [("memory_pressure", False), ("server_error", True)])
def test_other_503s_keep_the_ordinary_retries(tmp_path, monkeypatch, kind, with_picture):
    steps = [_look(_png(tmp_path / "a.png", "red"))] if with_picture else []
    result, seen = _run(tmp_path, monkeypatch, lambda _b, n: _refusal(kind) if n > len(steps) or not with_picture else None,
                        steps, cycles=1)

    assert result["failed"]
    assert PLACEHOLDER not in json.dumps(seen)
    assert all(_pictures(body) == with_picture for body in seen[int(with_picture):])

"""GroqHealer against fake HTTP responses. No network access."""

import io
import json
import urllib.error
from email.message import Message

import pytest

from src import healer
from src.healer import GROQ_MODEL, GROQ_RETRIES, GROQ_URL, GroqHealer, HealerError

PLAN = {
    "operations": [{"op": "normalize_text", "column": "status", "lowercase": True}],
    "notes": "ok",
}


def reply(content=json.dumps(PLAN), finish_reason="stop") -> bytes:
    choice = {"finish_reason": finish_reason, "message": {"content": content}}
    return json.dumps({"choices": [choice]}).encode()


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["retry-after"] = retry_after
    return urllib.error.HTTPError(GROQ_URL, code, "error", headers, io.BytesIO(b"details"))


@pytest.fixture
def fake(monkeypatch):
    """Queue bytes (a response body) or exceptions; records requests and waits."""

    class Fake:
        queue: list = []
        requests: list = []
        waits: list = []

    def urlopen(request, timeout):
        Fake.requests.append(request)
        item = Fake.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(item)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(healer.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(healer.time, "sleep", Fake.waits.append)
    return Fake


def test_success_and_request_shape(fake):
    fake.queue = [reply()]
    plan = GroqHealer()({"rows": 1})

    assert plan.operations[0].op == "normalize_text"
    request = fake.requests[0]
    body = json.loads(request.data)
    assert request.full_url == GROQ_URL
    assert request.get_header("Authorization") == "Bearer test-key"
    assert body["model"] == GROQ_MODEL == "openai/gpt-oss-120b"
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in body["messages"][0]["content"]
    assert json.loads(body["messages"][1]["content"]) == {"rows": 1}


def test_model_can_be_overridden(fake):
    fake.queue = [reply()]
    GroqHealer(model="other")({})
    assert json.loads(fake.requests[0].data)["model"] == "other"


def test_missing_key_makes_no_request(fake, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(HealerError, match="GROQ_API_KEY"):
        GroqHealer()({})
    assert not fake.requests


@pytest.mark.parametrize(
    "body, message",
    [
        (reply(finish_reason="length"), "finish_reason=length"),
        (reply(content="not json"), "unusable reply"),
        (reply(content='{"operations": [{"op": "run_code"}], "notes": ""}'), "unusable reply"),
        (reply(content=None), "unusable reply"),
        (b'{"choices": []}', "unusable reply"),
        (b"{}", "unusable reply"),
        (b"<html>", "request failed"),
    ],
)
def test_bad_replies_are_rejected(fake, body, message):
    fake.queue = [body]
    with pytest.raises(HealerError, match=message):
        GroqHealer()({})


@pytest.mark.parametrize("header, wait", [("2", 2.0), ("soon", 5.0), (None, 5.0)])
def test_rate_limit_is_retried(fake, header, wait):
    fake.queue = [http_error(429, header), reply()]
    assert GroqHealer()({}).notes == "ok"
    assert fake.waits == [wait]


def test_rate_limit_gives_up_after_the_retries(fake):
    fake.queue = [http_error(429, "1") for _ in range(GROQ_RETRIES + 1)]
    with pytest.raises(HealerError, match="HTTP 429"):
        GroqHealer()({})
    assert len(fake.requests) == GROQ_RETRIES + 1


@pytest.mark.parametrize("error", [http_error(429, "3600"), http_error(404)])
def test_errors_that_are_not_retried(fake, error):
    fake.queue = [error]
    with pytest.raises(HealerError, match=f"HTTP {error.code}: details"):
        GroqHealer()({})
    assert len(fake.requests) == 1 and not fake.waits


@pytest.mark.parametrize("error", [urllib.error.URLError("offline"), TimeoutError("slow")])
def test_network_errors(fake, error):
    fake.queue = [error]
    with pytest.raises(HealerError, match="request failed"):
        GroqHealer()({})

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import openai
import pytest

from astsearch.llm import MAX_FAILED_CALLS, PRICES, BudgetExceeded, CacheMiss, LLMClient

MESSAGES = [{"role": "user", "content": "hi"}]


class FakeAPI:
    """Every call returns a different sample, like a real model at temperature > 0."""

    def __init__(self):
        self.calls, self.lock = 0, threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **_):
        time.sleep(0.02)
        with self.lock:
            self.calls += 1
            text = f"sample {self.calls}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0))


@pytest.fixture
def client(tmp_path):
    llm = LLMClient(model="m", cache_path=tmp_path / "cache.sqlite", offline=True)
    llm.offline, llm._client = False, FakeAPI()
    return llm


def test_concurrent_identical_prompts_share_one_sample(client):
    with ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda _: client.chat(MESSAGES)[0], range(8)))
    assert client._client.calls == 1 and len(set(texts)) == 1


def test_repeat_calls_replay_for_free(client):
    first, _ = client.chat(MESSAGES)
    second, usage = client.chat(MESSAGES)
    assert first == second and usage.cached_calls == 1 and client._client.calls == 1


def test_sample_key_separates_samples(client):
    assert client.chat(MESSAGES, sample_key="a")[0] != client.chat(MESSAGES, sample_key="b")[0]


def test_offline_miss_raises_instead_of_calling_the_api(tmp_path):
    with pytest.raises(CacheMiss):
        LLMClient(model="m", cache_path=tmp_path / "cache.sqlite", offline=True).chat(MESSAGES)


def test_spend_is_priced_per_model(client, monkeypatch):
    monkeypatch.setitem(PRICES, "m", (2.0, 0.0))
    client.chat(MESSAGES)
    assert client.spent_usd() == pytest.approx(2.0)


def test_rows_from_before_models_were_recorded_keep_their_old_price(client):
    client._cache.put_first("legacy", {"text": "", "pt": 1_000_000, "ct": 1_000_000})
    assert client.spent_usd() == pytest.approx(0.80)


def test_spend_cap_is_a_hard_stop_from_the_first_paid_call(client):
    client._cache.put_first("past", {"text": "", "pt": 1_000_000, "ct": 0, "model": "m"})
    client.spend_cap_usd = 0.5
    for sample_key in ("a", "b"):
        with pytest.raises(BudgetExceeded):
            client.chat(MESSAGES, sample_key=sample_key)
    assert client._client.calls == 0


class ServerError(openai.InternalServerError):
    def __init__(self):
        pass


def always_fails(**_):
    raise ServerError()


def test_a_failed_call_is_counted_and_replays_as_an_empty_reply(client):
    client._client.chat.completions.create = always_fails
    assert client.chat(MESSAGES)[0] == "" and client.failed_calls == 1
    assert client.chat(MESSAGES)[0] == "" and client.failed_calls == 1


def test_an_outage_stops_the_run(client):
    client._client.chat.completions.create = always_fails
    for i in range(MAX_FAILED_CALLS):
        client.chat(MESSAGES, sample_key=str(i))
    with pytest.raises(ServerError):
        client.chat(MESSAGES, sample_key="one too many")


def test_requests_ask_for_the_cheaper_window(client):
    seen = {}
    original = client._client.chat.completions.create
    client._client.chat.completions.create = lambda **kw: (seen.update(kw), original(**kw))[1]
    client.chat(MESSAGES)
    assert seen["extra_body"] == {"metadata": {"completion_window": "balanced"}}



def test_a_reply_another_process_stored_first_wins(client, tmp_path):
    """Another process answers the same prompt between this one's cache check and its write: both pay, but both
    report and replay the first reply."""
    other = LLMClient(model="m", cache_path=tmp_path / "cache.sqlite", offline=True)
    put_first = client._cache.put_first

    def race(key, reply):
        other._cache.put_first(key, {"text": "first", "pt": 3, "ct": 4, "model": "m"})
        return put_first(key, reply)

    client._cache.put_first = race
    text, usage = client.chat(MESSAGES)
    assert text == "first" and (usage.prompt_tokens, usage.completion_tokens) == (3, 4)
    assert other.chat(MESSAGES)[0] == "first"

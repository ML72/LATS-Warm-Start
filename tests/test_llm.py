import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from astsearch.llm import PRICES, CacheMiss, LLMClient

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

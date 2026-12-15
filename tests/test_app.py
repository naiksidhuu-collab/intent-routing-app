import json, statistics, time
from pathlib import Path
import pytest
from app import app, router

ROOT = Path(__file__).parent.parent
MAX = 500


@pytest.fixture(scope="session")
def client():
    router()                      # load model once
    return app.test_client()


def post(c, payload):
    return c.post("/api/route", json=payload)


def test_parity_with_notebook_predictions(client):
    """App (CPU) must give the same intent/confidence the GPU export script produced."""
    for s in json.loads((ROOT / "parity_samples.json").read_text()):
        r = post(client, {"text": s["text"]}).get_json()
        assert r["intent"] == s["intent"], s["text"]
        assert abs(r["confidence"] - s["confidence"]) < 1e-2, s["text"]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": 42}, {"text": ["a"]},
                                      {"text": None}, {"text": "x" * (MAX + 1)}, [1, 2], "plain"])
def test_invalid_input_is_rejected(client, payload):
    r = post(client, payload)
    assert r.status_code == 400 and "error" in r.get_json()


def test_non_json_body(client):
    assert client.post("/api/route", data="hello", content_type="text/plain").status_code == 400


def test_boundary_length_accepted(client):
    assert post(client, {"text": "a" * MAX}).status_code == 200


def test_unseen_messages_are_split_into_routed_and_declined(client):
    inscope = ["what is the balance on my checking account", "please transfer fifty dollars to savings",
               "i lost my credit card what do i do"]
    outscope = ["what is the capital of australia and its population", "tell me about quantum entanglement in detail",
                "how many moons does jupiter have"]
    got = {t: post(client, {"text": t}).get_json() for t in inscope + outscope}
    print(json.dumps(got, indent=1))
    assert sum(got[t]["routed"] for t in inscope) >= 2
    assert sum(not got[t]["routed"] for t in outscope) >= 1


def test_cpu_latency(client):
    post(client, {"text": "warm up"})
    ms = []
    for _ in range(30):
        t = time.perf_counter(); post(client, {"text": "how do i reset my pin"}); ms.append((time.perf_counter() - t) * 1e3)
    print(f"median {statistics.median(ms):.0f} ms, max {max(ms):.0f} ms")
    assert statistics.median(ms) < 1000

import re

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from sepsis_app import api
from sepsis_app.config import get_settings
from sepsis_app.demo import CASES
from sepsis_app.pipeline import SepsisAssistant
from sepsis_app.retrieval import Retriever, load_passages
from sepsis_app.schemas import AskRequest, Labs, LLMAnswer, Patient, Turn
from sepsis_app.sofa import coagulation, liver, partial_sofa, renal

VOCAB = sorted({w for p in load_passages() for w in re.findall(r"[a-z]{4,}", p["text"].lower())})


def fake_embed(texts):
    """Word counts: enough to test the plumbing without OpenAI."""
    return [[float(re.findall(r"[a-z]{4,}", t.lower()).count(w)) + 1e-3 for w in VOCAB] for t in texts]


class FakeLLM:
    def __init__(self, cite):
        self.cite, self.messages = cite, None

    def __call__(self, messages):
        self.messages = messages
        return LLMAnswer(answer="ok", cited_passages=self.cite, missing_information=["GCS"])


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("OPENAI_API_KEY", "API_KEY", "APP_PASSWORD"):
        monkeypatch.setenv(k, "")
    get_settings.cache_clear()
    api.get_assistant.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("fn,cases", [
    (coagulation, {150: 0, 149: 1, 100: 1, 99: 2, 50: 2, 49: 3, 20: 3, 19: 4}),
    (liver, {1.1: 0, 1.2: 1, 1.9: 1, 2.0: 2, 5.9: 2, 6.0: 3, 11.9: 3, 12.0: 4}),
    (renal, {1.1: 0, 1.2: 1, 2.0: 2, 3.4: 2, 3.5: 3, 4.9: 3, 5.0: 4}),
])
def test_sofa_boundaries(fn, cases):
    assert {v: fn(v) for v in cases} == cases


def test_demo_sofa():
    got = [(s.coagulation, s.liver, s.cardiovascular, s.renal) for s in map(partial_sofa, CASES)]
    assert got == [(2, 1, 1, 2), (1, 0, 0, 1), (2, 2, 4, 3)]


def test_missing_values_are_not_zero():
    s = partial_sofa(Patient(patient_id="x"))
    assert s.liver is None and s.cardiovascular is None and "renal" in s.not_computed


def test_unit_mistakes_rejected():
    with pytest.raises(ValidationError):
        Labs(platelets=95000)
    with pytest.raises(ValidationError):
        Labs(wbc=18500)


def test_every_note_has_a_source():
    passages = load_passages()
    assert len(passages) == 12 and len({p["id"] for p in passages}) == 12
    assert all(p["source"] and p["url"].startswith("https://") and p["status"] for p in passages)


def test_retrieval_ranks_the_right_passage_first():
    hits = Retriever(fake_embed).search("norepinephrine vasopressor septic shock vasopressin", 3)
    assert hits[0].id == "ssc_2021_notes/vasopressors-and-blood-pressure"
    assert hits[0].similarity >= hits[1].similarity


def test_made_up_citations_are_separated():
    llm = FakeLLM(["ssc_2021_notes/corticosteroids", "invented/one"])
    out = SepsisAssistant(fake_embed, llm).ask(AskRequest(
        patient=CASES[2], question="Are corticosteroids suggested with vasopressor requirement?",
        history=[Turn(role="user", content="hi"), Turn(role="assistant", content="hello")]))
    assert [c.id for c in out.citations] == ["ssc_2021_notes/corticosteroids"]
    assert out.invalid_citations == ["invented/one"]
    assert [m["role"] for m in llm.messages] == ["system", "user", "assistant", "user"]
    assert "Superseded" in llm.messages[-1]["content"]


def test_api(monkeypatch):
    c = TestClient(api.app)
    body = CASES[0].model_dump()
    assert c.post("/sofa", json=body).json()["minimum_total"] == 6
    assert c.post("/analyze", json=body).status_code == 503
    monkeypatch.setenv("API_KEY", "k")
    get_settings.cache_clear()
    assert c.post("/analyze", json=body).status_code == 401
    h = {"X-API-Key": "k"}
    r = c.post("/analyze", json=body, headers=h)
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.text
    monkeypatch.setattr(api, "get_assistant", lambda: SepsisAssistant(fake_embed, FakeLLM([])))
    assert c.post("/analyze", json=body, headers=h).json()["answer"] == "ok"

    def boom(_):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(api, "get_assistant", lambda: SepsisAssistant(fake_embed, boom))
    r = c.post("/ask", json={"patient": body, "question": "Why?"}, headers=h)
    assert r.status_code == 502 and "secret" not in r.text


def test_streamlit_without_keys():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    assert not at.exception and "at least 6" in at.subheader[0].value
    at.sidebar.selectbox[0].select(CASES[2].patient_id).run()
    assert not at.exception and "at least 11" in at.subheader[0].value


def test_streamlit_ai_paths(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("APP_PASSWORD", "pw")
    get_settings.cache_clear()
    monkeypatch.setattr(SepsisAssistant, "from_settings",
                        classmethod(lambda cls, s=None: cls(fake_embed, FakeLLM(["sepsis3_notes/sepsis"]))))
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    assert not at.button
    at.sidebar.text_input[0].input("wrong").run()
    assert not at.button
    at.sidebar.text_input[0].input("pw").run()
    at.button[0].click().run()
    assert not at.exception and any(m.value == "ok" for m in at.markdown)
    at.chat_input[0].set_value("What is sepsis?").run()
    at.chat_input[0].set_value("And shock?").run()
    assert not at.exception and len(at.session_state.chat) == 4

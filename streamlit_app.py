"""Streamlit demo. SOFA works without keys; AI features need OPENAI_API_KEY and APP_PASSWORD."""
import hmac
import logging
import os
from datetime import date

import streamlit as st

st.set_page_config(page_title="Sepsis-Sentinel", layout="wide")

try:  # Streamlit Cloud secrets -> environment, before settings load
    for name in ("OPENAI_API_KEY", "APP_PASSWORD", "MODEL_NAME", "MAX_AI_CALLS_PER_DAY"):
        if name in st.secrets:
            os.environ.setdefault(name, str(st.secrets[name]))
except FileNotFoundError:
    pass

from sepsis_app.config import get_settings  # noqa: E402
from sepsis_app.demo import CASES  # noqa: E402
from sepsis_app.pipeline import SepsisAssistant  # noqa: E402
from sepsis_app.schemas import AskRequest, Turn  # noqa: E402
from sepsis_app.sofa import partial_sofa  # noqa: E402

settings = get_settings()


@st.cache_resource(show_spinner="Indexing guideline notes")
def assistant():
    return SepsisAssistant.from_settings(settings)


@st.cache_resource
def usage() -> dict:
    return {"day": None, "calls": 0}  # shared by all sessions, so a refresh does not reset it


def spend_call() -> bool:
    u = usage()
    if u["day"] != date.today():
        u.update(day=date.today(), calls=0)
    if u["calls"] >= settings.max_ai_calls_per_day:
        st.warning("The demo has reached its daily AI limit. Try again tomorrow.")
        return False
    u["calls"] += 1
    return True


def run(fn):
    if not spend_call():
        return None
    try:
        with st.spinner("Working"):
            return fn(assistant())
    except Exception:
        logging.exception("AI request failed")
        st.error("The AI request failed. See the server log.")
        return None


def show(answer):
    st.markdown(answer.answer)
    if answer.missing_information:
        st.markdown("**Data needed:** " + "; ".join(answer.missing_information))
    if answer.invalid_citations:
        st.warning("The model cited passages it was not given: " + ", ".join(answer.invalid_citations))
    for p in answer.citations:
        with st.expander(p.id):
            st.markdown(p.text)
            st.caption(f"{p.source}. {p.status}. {p.url}")


st.title("Sepsis-Sentinel")
st.warning("Educational demo with invented patients. Not for clinical use.")

names = [c.patient_id for c in CASES]
patient = CASES[names.index(st.sidebar.selectbox("Case", names))]
if st.session_state.get("case") != patient.patient_id:
    st.session_state.update(case=patient.patient_id, analysis=None, chat=[])

ai_ready = bool(settings.openai_api_key and settings.app_password)
unlocked = False
if ai_ready:
    typed = st.sidebar.text_input("Access code for AI features", type="password")
    unlocked = hmac.compare_digest(typed.encode(), settings.app_password.encode())
    if typed and not unlocked:
        st.sidebar.error("Incorrect access code")
else:
    st.sidebar.info("AI features are off. Set OPENAI_API_KEY and APP_PASSWORD to enable them.")

case_tab, ai_tab, chat_tab = st.tabs(["Case", "AI review", "Ask"])

with case_tab:
    st.markdown(f"**{patient.age}-year-old {patient.sex}.** {patient.note}")
    v, lab = patient.vitals, patient.labs
    rows = [("MAP", v.map, "mmHg"), ("Heart rate", v.heart_rate, "/min"), ("Resp. rate", v.respiratory_rate, "/min"),
            ("Temperature", v.temperature_c, "°C"), ("SpO2", v.spo2, "%"), ("Lactate", lab.lactate, "mmol/L"),
            ("Creatinine", lab.creatinine, "mg/dL"), ("Bilirubin", lab.bilirubin, "mg/dL"),
            ("Platelets", lab.platelets, "10³/µL"), ("WBC", lab.wbc, "10³/µL")]
    cols = st.columns(5)
    for i, (label, value, unit) in enumerate(rows):
        cols[i % 5].metric(label, f"{value:g} {unit}")
    s = partial_sofa(patient)
    st.subheader(f"Partial SOFA: at least {s.minimum_total}")
    st.write({k: getattr(s, k) for k in ("coagulation", "liver", "cardiovascular", "renal")})
    st.caption("Computed from the values above. Not computed: " + ", ".join(s.not_computed) + " (need PaO2/FiO2 and GCS).")

with ai_tab:
    if not unlocked:
        st.info("Enter the access code to use AI features." if ai_ready else "AI features are off.")
    elif st.button("Review this case", type="primary"):
        st.session_state.analysis = run(lambda a: a.analyze(patient))
    if st.session_state.analysis:
        show(st.session_state.analysis)

with chat_tab:
    for turn in st.session_state.chat:
        st.chat_message(turn.role).markdown(turn.content)
    if question := st.chat_input("Ask about this case", disabled=not unlocked, max_chars=2000):
        st.chat_message("user").markdown(question)
        if len(question.strip()) < 3:
            st.info("Please ask a full question.")
        else:
            history = [Turn(role=t.role, content=t.content[:8000]) for t in st.session_state.chat[-10:]]
            result = run(lambda a: a.ask(AskRequest(patient=patient, question=question, history=history)))
            if result:
                with st.chat_message("assistant"):
                    show(result)
                st.session_state.chat += [Turn(role="user", content=question),
                                          Turn(role="assistant", content=result.answer[:8000])]

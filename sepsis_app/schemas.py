"""Request and response models. Ranges reject impossible values and common unit mistakes."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Vitals(Strict):
    heart_rate: float | None = Field(None, ge=0, le=350)
    systolic_bp: float | None = Field(None, ge=0, le=350)
    diastolic_bp: float | None = Field(None, ge=0, le=250)
    map: float | None = Field(None, ge=0, le=300, description="mmHg")
    respiratory_rate: float | None = Field(None, ge=0, le=100)
    temperature_c: float | None = Field(None, ge=20, le=45)
    spo2: float | None = Field(None, ge=0, le=100)


class Labs(Strict):
    wbc: float | None = Field(None, ge=0, le=500, description="10^3/uL, e.g. 18.5")
    platelets: float | None = Field(None, ge=0, le=2500, description="10^3/uL, e.g. 95")
    creatinine: float | None = Field(None, ge=0, le=40, description="mg/dL")
    bilirubin: float | None = Field(None, ge=0, le=80, description="mg/dL")
    lactate: float | None = Field(None, ge=0, le=40, description="mmol/L")


class Patient(Strict):
    patient_id: str = Field(max_length=64)
    age: int | None = Field(None, ge=18, le=120)
    sex: Literal["female", "male"] | None = None
    vitals: Vitals = Vitals()
    labs: Labs = Labs()
    norepinephrine_mcg_kg_min: float = Field(0, ge=0, le=5)
    note: str = Field("", max_length=4000)


class PartialSOFA(BaseModel):
    """Components computable from the data given. None means not computed, not zero."""
    coagulation: int | None
    liver: int | None
    cardiovascular: int | None
    renal: int | None
    minimum_total: int
    not_computed: list[str]


class Passage(BaseModel):
    id: str
    text: str
    source: str
    url: str
    status: str
    similarity: float


class LLMAnswer(BaseModel):
    """What the model must return."""
    model_config = ConfigDict(extra="forbid")
    answer: str
    cited_passages: list[str]
    missing_information: list[str]


class Answer(BaseModel):
    answer: str
    citations: list[Passage]
    invalid_citations: list[str]
    missing_information: list[str]
    sofa: PartialSOFA


class Turn(Strict):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(Strict):
    patient: Patient
    question: str = Field(min_length=3, max_length=2000)
    history: list[Turn] = Field(default=[], max_length=20)

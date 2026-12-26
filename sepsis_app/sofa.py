"""SOFA components from labs, MAP and norepinephrine. Respiration and CNS need PaO2/FiO2 and GCS."""
from bisect import bisect_right

from sepsis_app.schemas import PartialSOFA, Patient


def coagulation(platelets: float) -> int:
    return 4 - bisect_right([20, 50, 100, 150], platelets)


def liver(bilirubin: float) -> int:
    return bisect_right([1.2, 2.0, 6.0, 12.0], round(bilirubin, 1))


def renal(creatinine: float) -> int:
    return bisect_right([1.2, 2.0, 3.5, 5.0], round(creatinine, 1))


def cardiovascular(map_mmhg: float | None, norepinephrine: float) -> int | None:
    if norepinephrine > 0:
        return 4 if norepinephrine > 0.1 else 3
    if map_mmhg is None:
        return None
    return int(map_mmhg < 70)


def partial_sofa(p: Patient) -> PartialSOFA:
    parts = {
        "coagulation": None if p.labs.platelets is None else coagulation(p.labs.platelets),
        "liver": None if p.labs.bilirubin is None else liver(p.labs.bilirubin),
        "cardiovascular": cardiovascular(p.vitals.map, p.norepinephrine_mcg_kg_min),
        "renal": None if p.labs.creatinine is None else renal(p.labs.creatinine),
    }
    return PartialSOFA(
        **parts,
        minimum_total=sum(v for v in parts.values() if v is not None),
        not_computed=["respiration", "cns", *(k for k, v in parts.items() if v is None)],
    )

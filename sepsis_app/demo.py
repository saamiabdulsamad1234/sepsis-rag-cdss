"""Three invented cases. They carry no model score because no trained model ships with the repo."""
from sepsis_app.schemas import Labs, Patient, Vitals

CASES = [
    Patient(patient_id="Demo 1: pneumonia", age=67, sex="male",
            vitals=Vitals(heart_rate=118, systolic_bp=92, diastolic_bp=58, map=69, respiratory_rate=28, temperature_c=38.8, spo2=91),
            labs=Labs(wbc=18.5, platelets=95, creatinine=2.4, bilirubin=1.8, lactate=3.2),
            note="Suspected pneumonia. Rising oxygen requirement on 6 L nasal cannula."),
    Patient(patient_id="Demo 2: urinary infection", age=54, sex="female",
            vitals=Vitals(heart_rate=105, systolic_bp=108, diastolic_bp=68, map=81, respiratory_rate=22, temperature_c=38.2, spo2=94),
            labs=Labs(wbc=14.2, platelets=145, creatinine=1.3, bilirubin=1.1, lactate=2.1),
            note="Fever and flank pain. Urine culture pending. Responded to fluids."),
    Patient(patient_id="Demo 3: shock, abdominal source", age=72, sex="male", norepinephrine_mcg_kg_min=0.15,
            vitals=Vitals(heart_rate=135, systolic_bp=78, diastolic_bp=45, map=56, respiratory_rate=32, temperature_c=39.5, spo2=87),
            labs=Labs(wbc=24.8, platelets=62, creatinine=3.8, bilirubin=3.2, lactate=5.8),
            note="On norepinephrine. CT suggests bowel perforation. Surgery consulted."),
]

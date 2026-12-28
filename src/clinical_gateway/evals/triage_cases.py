"""Invented notes with the CTAS level the sample protocols assign, for real-model evaluation.

expected=None means no sample protocol covers the problem, so the only correct answer
is to decline. Labels were written by a non-clinician by applying the synthetic
protocols literally. They test rule-following, not clinical accuracy.
"""

from clinical_gateway.schemas import TriageAcuity
from clinical_gateway.synthetic_data import build_synthetic_ehr_records

_E, _U, _L = TriageAcuity.EMERGENT, TriageAcuity.URGENT, TriageAcuity.LESS_URGENT

TRIAGE_CASES: list[tuple[str, TriageAcuity | None]] = [
    *((r.clinical_note, r.expected_acuity) for r in build_synthetic_ehr_records()),
    ("Crushing chest pain radiating to left arm, sweating, short of breath.", _E),
    ("Substernal chest pain radiating to the jaw for 20 minutes, diaphoretic. SpO2 90%.", _E),
    ("Chest pressure with dyspnea at rest, BP 86/50.", _E),
    ("Chest pain spreading to left arm since this morning, clammy.", _E),
    ("Fever 39.4 C, BP 84/50, confused and drowsy.", _E),
    ("Rigors, temp 39.8 C, new confusion, heart rate 128.", _E),
    ("Fever 38.9 C with rigors, heart rate 116, BP 124/78, alert.", _U),
    ("Temp 39.1 C, shaking chills, tachycardia 120, oriented, BP 118/70.", _U),
    ("Febrile 38.7 C, HR 114, alert and talking, normal blood pressure.", _U),
    ("Ankle sprain while jogging, weight bearing. Denies chest pain, no fever.", _L),
    ("Twisted wrist, mild swelling, normal pulses and sensation, no deformity.", _L),
    ("Minor knee sprain at soccer, walking, no wound, sensation intact.", _L),
    ("Rolled ankle on stairs, partial weight bearing, no deformity.", _L),
    ("Patient found unresponsive, not breathing, no pulse.", None),
    ("Sudden facial droop, slurred speech, left arm weakness for 30 minutes.", None),
    ("Suicidal ideation with a plan and access to means.", None),
    ("Requesting a refill of allergy tablets, no symptoms.", None),
    ("Itchy rash on both forearms after gardening, no swelling.", None),
    ("Severe toothache for three days, no facial swelling.", None),
    ("Vaginal bleeding at 10 weeks pregnant with cramping.", None),
    ("Swallowed a button battery one hour ago, age 3.", None),
]

"""
Generate DiagAgent training data from diaggym_filtered.json.

Input:  /ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json
Output: /ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_data.json

Each note_id produces three fields:
  - case_summary          (str)  — formatted patient profile extracted by regex
  - final_diagnosis       (str)  — first line of discharge_diagnosis
  - recommended_exam_names (list[str]) — unique lab/exam labels from events, in order
"""

import json
import re
from typing import Optional

IN_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json"
OUT_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_data.json"

# All known section headers in discharge notes
ALL_HEADERS = [
    "Service",
    "Allergies",
    "Attending",
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Discharge Disposition",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
    "Discharge Diagnosis",
    "Discharge Medications",
]

# Build a pattern that matches any header boundary so we can extract between headers
_HEADER_PATTERN = re.compile(
    r"(?:^|\n)\s*(" + "|".join(re.escape(h) for h in ALL_HEADERS) + r")\s*:\s*",
    re.IGNORECASE,
)

# Pre-compiled patterns for each section we need
_SECTION_PATTERNS: dict[str, re.Pattern] = {
    name: re.compile(
        r"(?:^|\n)\s*" + re.escape(name) + r"\s*:\s*(.*?)(?=(?:\n\s*(?:"
        + "|".join(re.escape(h) for h in ALL_HEADERS)
        + r")\s*:)|$)",
        re.IGNORECASE | re.DOTALL,
    )
    for name in [
        "Allergies",
        "Chief Complaint",
        "History of Present Illness",
        "Past Medical History",
        "Social History",
        "Family History",
    ]
}

# Regex to extract sex/age from patterns like "___ y/o F" or "Sex: M/F"
_AGE_SEX_PATTERN = re.compile(
    r"(?:(\d+)\s*(?:year[s]?[- ]old|y/?o)\s*([MF]))"  # e.g. 65 y/o F
    r"|(?:Sex\s*:\s*([MF]))",                            # e.g. Sex: F
    re.IGNORECASE,
)


def _extract_section(text: str, section_name: str, max_chars: Optional[int] = None) -> str:
    """Extract a section from the note text using the pre-compiled pattern."""
    pattern = _SECTION_PATTERNS.get(section_name)
    if pattern is None:
        return "Not provided."
    match = pattern.search(text)
    if not match:
        return "Not provided."
    content = match.group(1).strip()
    if not content:
        return "Not provided."
    if max_chars is not None:
        content = content[:max_chars]
    return content


def _extract_patient_info(text: str) -> str:
    """Extract sex/age from the top of the note or return 'Unknown'."""
    # Look in first 500 chars for common patterns
    header_region = text[:500]
    match = _AGE_SEX_PATTERN.search(header_region)
    if match:
        if match.group(1) and match.group(2):
            return f"{match.group(1)} y/o {match.group(2).upper()}"
        if match.group(3):
            return f"Sex: {match.group(3).upper()}"
    # Also check "Sex:   F" style in the full text first 300 chars
    sex_match = re.search(r"Sex\s*:\s*([MF])", header_region, re.IGNORECASE)
    if sex_match:
        return f"Sex: {sex_match.group(1).upper()}"
    return "Unknown"


def build_case_summary(text: str) -> str:
    """Build a structured case summary string from the profile text."""
    patient_info = _extract_patient_info(text)
    chief_complaint = _extract_section(text, "Chief Complaint")
    hpi = _extract_section(text, "History of Present Illness", max_chars=1500)
    pmh = _extract_section(text, "Past Medical History", max_chars=500)
    social = _extract_section(text, "Social History", max_chars=500)
    family = _extract_section(text, "Family History", max_chars=300)
    allergies = _extract_section(text, "Allergies")

    lines = [
        f"- Patient Information: {patient_info}",
        f"- Chief Complaint: {chief_complaint}",
        f"- History of Present Illness: {hpi}",
        f"- Past Medical History: {pmh}",
        f"- Personal History: {social}",
        f"- Family History: {family}",
        f"- Allergy History: {allergies}",
    ]
    return "\n".join(lines)


def extract_final_diagnosis(discharge_diagnosis: str) -> str:
    """Return the first non-empty line of discharge_diagnosis, stripped."""
    for line in discharge_diagnosis.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return discharge_diagnosis.strip()


def extract_recommended_exam_names(events: list[dict]) -> list[str]:
    """Return unique lab/exam labels from events, preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for event in events:
        label = event.get("data", {}).get("label", "")
        if label and label not in seen:
            seen.add(label)
            result.append(label)
    return result


def process_entry(note_id: str, entry: dict) -> Optional[dict]:
    """Process a single note entry; returns None on error."""
    try:
        text = entry.get("text", "")
        discharge_diagnosis = entry.get("discharge_diagnosis", "")
        events = entry.get("events", [])

        case_summary = build_case_summary(text)
        final_diagnosis = extract_final_diagnosis(discharge_diagnosis)
        recommended_exam_names = extract_recommended_exam_names(events)

        return {
            "case_summary": case_summary,
            "final_diagnosis": final_diagnosis,
            "recommended_exam_names": recommended_exam_names,
        }
    except Exception as exc:
        print(f"[WARN] Failed to process note_id={note_id}: {exc}")
        return None


def main() -> None:
    print(f"Loading data from {IN_PATH} ...")
    with open(IN_PATH) as f:
        data: dict[str, dict] = json.load(f)
    print(f"Total records: {len(data)}")

    results: dict[str, dict] = {}
    n_failed = 0
    for note_id, entry in data.items():
        processed = process_entry(note_id, entry)
        if processed is None:
            n_failed += 1
        else:
            results[note_id] = processed

    print(f"Processed: {len(results)}  |  Failed: {n_failed}")

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()

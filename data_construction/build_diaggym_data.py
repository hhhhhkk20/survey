"""
MIMIC-IV discharge note parser + examination event builder for DiagGym.

Usage:
  python build_diaggym_data.py          # Step 1: parse notes -> diaggym_raw.json
  python build_diaggym_data.py events   # Step 2: add events -> diaggym_with_events.json
"""
import csv, datetime, gzip, json, re, sys
from collections import defaultdict
from pathlib import Path

DISCHARGE_CSV = "/ThetaAI/wenna/survey/diaggym_repro/data/raw/note/discharge.csv.gz"
ADMISSIONS_CSV = "/ThetaAI/wenna/multimodal/data/mimic-iv/hosp/admissions.csv.gz"
OUT_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_raw.json"

LABEVENTS_CSV = "/ThetaAI/wenna/multimodal/data/mimic-iv/hosp/labevents.csv.gz"
MICRO_CSV = "/ThetaAI/wenna/multimodal/data/mimic-iv/hosp/microbiologyevents.csv.gz"
RADIOLOGY_CSV = "/ThetaAI/wenna/survey/diaggym_repro/data/raw/note/radiology.csv.gz"
D_LABITEMS_CSV = "/ThetaAI/wenna/multimodal/data/mimic-iv/hosp/d_labitems.csv.gz"
OUT_WITH_EVENTS = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_with_events.json"

ALL_HEADERS = [
    "Service", "Allergies", "Attending", "Chief Complaint",
    "Major Surgical or Invasive Procedure", "History of Present Illness",
    "Past Medical History", "Social History", "Family History",
    "Physical Exam", "Pertinent Results", "Brief Hospital Course",
    "Discharge Disposition", "Discharge Condition",
    "Discharge Instructions", "Followup Instructions",
    "Discharge Diagnosis", "Discharge Medications",
]


def extract_section(text: str, header: str, next_headers: list) -> str:
    pattern = re.compile(
        rf"(?i){re.escape(header)}:\s*(.*?)(?=\n(?:{'|'.join(re.escape(h) for h in next_headers)}):|$)",
        re.DOTALL,
    )
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def parse_note(text: str) -> dict:
    def get(header):
        others = [h for h in ALL_HEADERS if h != header]
        return extract_section(text, header, others)

    phys_match = re.search(r"(?i)Physical Exam:", text)
    if not phys_match:
        return None

    profile_text = text[: phys_match.start()].strip()
    physical_exam_text = get("Physical Exam")
    discharge_diagnosis = get("Discharge Diagnosis")
    past_medical_history = get("Past Medical History")

    if not discharge_diagnosis.strip():
        return None

    return {
        "text": profile_text,
        "physical_exam_text": physical_exam_text,
        "discharge_diagnosis": discharge_diagnosis.strip(),
        "past_medical_history": past_medical_history.strip(),
    }


def main():
    print("Loading admissions ...")
    admit_map = {}
    with gzip.open(ADMISSIONS_CSV, "rt") as f:
        for row in csv.DictReader(f):
            admit_map[row["hadm_id"]] = row["admittime"]
    print(f"  {len(admit_map)} admissions loaded")

    print("Parsing discharge notes ...")
    records = {}
    skipped = 0
    with gzip.open(DISCHARGE_CSV, "rt") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["note_type"] not in ("Discharge summary", "DS"):
                continue
            note_id = row["note_id"]
            hadm_id = row["hadm_id"]
            if hadm_id not in admit_map:
                skipped += 1
                continue
            parsed = parse_note(row["text"])
            if parsed is None:
                skipped += 1
                continue
            parsed["hadm_id"] = hadm_id
            parsed["subject_id"] = row["subject_id"]
            parsed["admittime"] = admit_map[hadm_id]
            records[note_id] = parsed
            if (i + 1) % 10000 == 0:
                print(f"  processed {i+1} rows, kept {len(records)}, skipped {skipped}")

    print(f"Kept {len(records)} notes, skipped {skipped}")
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(records, f)
    print(f"Saved to {OUT_PATH}")


def parse_time(s: str):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def is_within_window(charttime_str: str, admittime_str: str, before_h=24, after_h=24) -> bool:
    ct = parse_time(charttime_str)
    at = parse_time(admittime_str)
    if ct is None or at is None:
        return False
    delta = ct - at
    return -datetime.timedelta(hours=before_h) <= delta <= datetime.timedelta(hours=after_h)


def build_events(raw_records: dict) -> dict:
    hadm_to_notes = {}
    for note_id, rec in raw_records.items():
        hadm_to_notes.setdefault(rec["hadm_id"], []).append(note_id)

    print("Loading d_labitems ...")
    itemid_label = {}
    with gzip.open(D_LABITEMS_CSV, "rt") as f:
        for row in csv.DictReader(f):
            itemid_label[row["itemid"]] = row["label"]

    for rec in raw_records.values():
        rec["events"] = []

    print("Loading labevents ...")
    n_lab = 0
    with gzip.open(LABEVENTS_CSV, "rt") as f:
        for i, row in enumerate(csv.DictReader(f)):
            hadm_id = row.get("hadm_id", "")
            if hadm_id not in hadm_to_notes:
                continue
            charttime = row.get("charttime", "") or row.get("storetime", "")
            for note_id in hadm_to_notes[hadm_id]:
                admittime = raw_records[note_id]["admittime"]
                if not is_within_window(charttime, admittime):
                    continue
                label = itemid_label.get(row["itemid"], row.get("label", "Unknown"))
                value = row.get("value", "")
                num_val = row.get("valuenum", "")
                unit = row.get("valueuom", "")
                ref_lo = row.get("ref_range_lower", "")
                ref_hi = row.get("ref_range_upper", "")
                lab_data = f"Value: {value}; Numeric Value: {num_val}; Units: {unit}"
                if ref_lo and ref_hi:
                    lab_data += f"; Reference Range: {ref_lo} - {ref_hi}"
                raw_records[note_id]["events"].append({
                    "time": charttime,
                    "data": {"label": label, "lab_data": lab_data},
                })
                n_lab += 1
            if (i + 1) % 5_000_000 == 0:
                print(f"  labevents: {i+1} rows, {n_lab} matched")
    print(f"  Lab events matched: {n_lab}")

    print("Loading microbiologyevents ...")
    n_micro = 0
    with gzip.open(MICRO_CSV, "rt") as f:
        for row in csv.DictReader(f):
            hadm_id = row.get("hadm_id", "")
            if hadm_id not in hadm_to_notes:
                continue
            charttime = row.get("charttime", "") or row.get("storetime", "")
            for note_id in hadm_to_notes[hadm_id]:
                admittime = raw_records[note_id]["admittime"]
                if not is_within_window(charttime, admittime):
                    continue
                label = row.get("test_name", "Microbiology Test")
                org = row.get("org_name", "")
                result_str = f"Organism: {org}" if org else "No growth"
                raw_records[note_id]["events"].append({
                    "time": charttime,
                    "data": {"label": label, "lab_data": result_str},
                })
                n_micro += 1
    print(f"  Micro events matched: {n_micro}")

    print("Loading radiology ...")
    n_rad = 0
    with gzip.open(RADIOLOGY_CSV, "rt") as f:
        for row in csv.DictReader(f):
            hadm_id = row.get("hadm_id", "")
            if hadm_id not in hadm_to_notes:
                continue
            charttime = row.get("charttime", "") or row.get("storetime", "")
            for note_id in hadm_to_notes[hadm_id]:
                admittime = raw_records[note_id]["admittime"]
                if not is_within_window(charttime, admittime):
                    continue
                text = row.get("text", "")
                exam_name = "Radiology"
                for line in text.split("\n")[:5]:
                    if line.strip().upper().startswith("EXAMINATION:"):
                        exam_name = line.split(":", 1)[-1].strip()
                        break
                raw_records[note_id]["events"].append({
                    "time": charttime,
                    "data": {"label": exam_name, "lab_data": text[:2000]},
                })
                n_rad += 1
    print(f"  Radiology events matched: {n_rad}")

    kept = {k: v for k, v in raw_records.items() if v["events"]}
    print(f"Records with >= 1 event: {len(kept)} / {len(raw_records)}")
    return kept


def build_events_main():
    print("Loading raw records ...")
    with open("/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_raw.json") as f:
        raw = json.load(f)
    with_events = build_events(raw)
    with open(OUT_WITH_EVENTS, "w") as f:
        json.dump(with_events, f)
    print(f"Saved {len(with_events)} records to {OUT_WITH_EVENTS}")


if __name__ == "__main__":
    if sys.argv[1:] == ["events"]:
        build_events_main()
    else:
        main()

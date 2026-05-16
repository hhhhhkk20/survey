"""
Two LLM passes over diaggym_with_events.json:
  Pass 1: Check if discharge_diagnosis appears in past_medical_history (filter)
  Pass 2: Reformat physical_exam_text into structured JSON list
"""
import json, sys
sys.path.insert(0, "/ThetaAI/wenna/survey/code/data_construction")
from utils import chat_batch_generate

MODEL_PATH = "/ThetaAI/wenna/survey/diaggym_repro/models/Qwen2.5-7B-Instruct"
IN_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_with_events.json"
OUT_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json"
GPU_IDS = "0,1,2,3"

PMH_CHECK_SYSTEM = (
    "You are a highly knowledgeable and detail-oriented medical expert. "
    "Your task is to analyze and compare the provided discharge diagnoses with the patient's "
    "past medical history to determine whether any of the diagnoses in the discharge diagnoses "
    "are explicitly mentioned in the past medical history. "
    "Just output Yes or No without any other word."
)

REFORMAT_SYSTEM = (
    "You are a highly skilled and detail-oriented medical expert. Your task is to analyze a "
    "given physical exam report written in free text and convert it into a structured JSON format. "
    "Each JSON entry should represent a single examination that is typically completed in one step "
    "(e.g., height and weight measured together, blood pressure as a single reading). "
    "Do not split examinations into smaller components unless they are explicitly presented as "
    "separate tests in the input. Only include pre-admission physical examinations that are "
    "relevant to the initial diagnosis. Do not include any post-admission or discharge-related "
    "physical examination information. Just output the JSON without any additional text or explanation."
)


def make_pmh_check_messages(dx: str, pmh: str) -> list:
    return [
        {"role": "system", "content": PMH_CHECK_SYSTEM},
        {"role": "user", "content": (
            f"INPUT DATA:\n"
            f"Discharge Diagnoses: {dx}\n"
            f"Past Medical History: {pmh}\n\n"
            f"OUTPUT FORMAT:\nYes/No"
        )},
    ]


def make_reformat_messages(physical_exam: str) -> list:
    return [
        {"role": "system", "content": REFORMAT_SYSTEM},
        {"role": "user", "content": (
            f"INPUT DATA:\n"
            f"Physical Exam: {physical_exam}\n\n"
            f"OUTPUT FORMAT:\n"
            '[\n    {"exam_name": "Name of the exam", "exam_results": "results"}\n]'
        )},
    ]


def parse_reformat_output(text: str) -> list:
    try:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except Exception:
        pass
    return []


def main():
    print("Loading data ...")
    with open(IN_PATH) as f:
        data = json.load(f)
    note_ids = list(data.keys())
    print(f"Total records: {len(note_ids)}")

    print("\nPass 1: PMH leakage check ...")
    pmh_messages = [
        make_pmh_check_messages(data[nid]["discharge_diagnosis"], data[nid]["past_medical_history"])
        for nid in note_ids
    ]
    pmh_results = chat_batch_generate(MODEL_PATH, pmh_messages, max_tokens=4, temperature=0.0, gpu_ids=GPU_IDS)

    leakage_ids = set()
    for nid, result in zip(note_ids, pmh_results):
        if result and result.strip().lower().startswith("yes"):
            leakage_ids.add(nid)
    print(f"  Filtered by PMH leakage: {len(leakage_ids)} / {len(note_ids)}")

    clean_ids = [nid for nid in note_ids if nid not in leakage_ids]
    print(f"  Remaining: {len(clean_ids)}")

    print("\nPass 2: Physical exam reformatting ...")
    reformat_messages = [
        make_reformat_messages(data[nid]["physical_exam_text"])
        for nid in clean_ids
    ]
    reformat_results = chat_batch_generate(
        MODEL_PATH, reformat_messages, max_tokens=1024, temperature=0.0, gpu_ids=GPU_IDS, batch_size=256
    )

    n_failed = 0
    result_data = {}
    for nid, raw_out in zip(clean_ids, reformat_results):
        parsed = parse_reformat_output(raw_out or "")
        if not parsed:
            n_failed += 1
            continue
        rec = data[nid].copy()
        rec["reformat_physical_exam"] = parsed
        del rec["physical_exam_text"]
        del rec["past_medical_history"]
        result_data[nid] = rec

    print(f"  Reformat failed/empty: {n_failed}")
    print(f"  Final kept: {len(result_data)}")

    with open(OUT_PATH, "w") as f:
        json.dump(result_data, f)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()

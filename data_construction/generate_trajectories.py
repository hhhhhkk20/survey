"""
Generate cold-start SFT trajectories for DiagAgent using a 14B teacher model
and a DiagGym environment server.

Inputs:
  - DIAGAGENT_DATA_PATH  : diagagent_data.json  (case_summary, final_diagnosis, recommended_exam_names)
  - DIAGGYM_REF_DATA_PATH: diaggym_filtered.json (text, discharge_diagnosis, reformat_physical_exam)

Output:
  - OUT_PATH: diagagent_trajectories.json  — list of multi-turn message lists (cold-start SFT format)

Resume: if OUT_PATH already exists, completed note_ids are skipped automatically.
"""

import json
import os
import re
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEACHER_MODEL_PATH = "/ThetaAI/lmj/models/Qwen2.5-14B-Instruct/"
DIAGGYM_API_BASE = "http://localhost:8079/v1"
DIAGGYM_MODEL_NAME = "DiagGym"
DIAGAGENT_DATA_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_data.json"
DIAGGYM_REF_DATA_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json"
OUT_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diagagent_trajectories.json"

GPU_IDS = "4,5,6,7"
MAX_TURNS = 12
N_CASES = 16000
TEACHER_BATCH_SIZE = 32
SEP = "<SEP>"

INSTRUCTION = (
    "You are a medical AI assistant. Help the doctor with diagnosis by analyzing patient information, "
    "suggesting relevant tests, and providing a final diagnosis when sufficient information is available.\n\n"
    "RESPONSE FORMAT:\n\n"
    "If more information is needed:\n"
    "```\n"
    "Current diagnosis: [your diagnosis according to the information provided]\n"
    "Based on the patient's initial presentation, the following investigation(s) should be performed: "
    "[one additional test]\n"
    "Reason: [reason for the test]\n"
    "```\n\n"
    "If sufficient information exists for diagnosis:\n"
    "```\n"
    "The available information is sufficient to make a diagnosis. \n\n"
    "Diagnosis: [Diagnosis result]\n"
    "Reason: [Diagnosis reason]\n"
    "```"
)

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_EXAM_REQUEST_PATTERN = re.compile(
    r"should be performed\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE
)
_FINAL_DIAG_MARKER = "The available information is sufficient"


def parse_exam_request(text: str) -> Optional[str]:
    """Extract the requested exam name from the assistant's response."""
    match = _EXAM_REQUEST_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return None


def is_final_diagnosis(text: str) -> bool:
    """Return True if the assistant response indicates a final diagnosis."""
    return _FINAL_DIAG_MARKER.lower() in text.lower()


# ---------------------------------------------------------------------------
# DiagGym API
# ---------------------------------------------------------------------------

def query_diaggym(
    client,
    context: str,
    past_events: list[tuple[str, str]],
    exam_name: str,
) -> str:
    """
    Call DiagGym to get the result for a requested exam.

    context       : full profile text + "\n\nFinal Diagnosis:\n" + discharge_diagnosis
    past_events   : list of (exam_name, exam_result) already performed
    exam_name     : the exam the agent wants to perform next
    Returns       : exam result string
    """
    ctx = context + "\nThe following summarizes the results from the patient's medical examination:\n"
    if not past_events:
        prompt = ctx + f"Exam name:\n{exam_name}\nExam results:\n"
    else:
        past_parts = [f"Exam name:\n{n}\nExam results:\n{r}" for n, r in past_events]
        prompt = ctx + SEP.join(past_parts) + SEP + f"Exam name:\n{exam_name}\nExam results:\n"

    try:
        response = client.completions.create(
            model=DIAGGYM_MODEL_NAME,
            prompt=prompt,
            max_tokens=512,
            temperature=0.0,
            stop=[SEP, "<|endoftext|>"],
        )
        result_text = response.choices[0].text.strip()
        return result_text if result_text else "No result available."
    except Exception as exc:
        print(f"[WARN] DiagGym API error for exam '{exam_name}': {exc}")
        return "No result available."


# ---------------------------------------------------------------------------
# Physical exam lookup helper
# ---------------------------------------------------------------------------

def lookup_physical_exam(
    exam_name: str,
    reformat_physical_exam: list[dict],
) -> Optional[str]:
    """
    If exam_name matches any entry in reformat_physical_exam (case-insensitive),
    return its exam_results; otherwise return None.
    """
    query = exam_name.lower().strip()
    for item in reformat_physical_exam:
        stored_name = item.get("exam_name", "").lower().strip()
        if stored_name and (query in stored_name or stored_name in query):
            return item.get("exam_results", "")
    return None


# ---------------------------------------------------------------------------
# Teacher batch inference
# ---------------------------------------------------------------------------

def build_teacher_llm():
    """Initialize the vLLM LLM engine for the teacher model."""
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_IDS
    from transformers import AutoTokenizer  # noqa: F401
    from vllm import LLM, SamplingParams  # noqa: F401

    llm = LLM(
        model=TEACHER_MODEL_PATH,
        tensor_parallel_size=len(GPU_IDS.split(",")),
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
    )
    return llm


def format_prompts_for_teacher(
    messages_batch: list[list[dict]],
    tokenizer,
) -> list[str]:
    """Apply chat template to each message list and return prompt strings."""
    prompts = []
    for messages in messages_batch:
        # Prepend system message
        full_messages = [{"role": "system", "content": INSTRUCTION}] + messages
        prompt = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt)
    return prompts


def batch_generate(
    llm,
    tokenizer,
    messages_batch: list[list[dict]],
) -> list[str]:
    """Run batch inference and return list of generated text strings."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.7, max_tokens=512)
    prompts = format_prompts_for_teacher(messages_batch, tokenizer)
    outputs = llm.generate(prompts, params)
    return [out.outputs[0].text for out in outputs]


# ---------------------------------------------------------------------------
# Main trajectory generation loop
# ---------------------------------------------------------------------------

def generate_trajectories(
    cases: list[dict],
    ref_data: dict[str, dict],
    llm,
    tokenizer,
    diaggym_client,
) -> list[list[dict]]:
    """
    Generate multi-turn SFT trajectories for a list of cases.

    Each case dict has: note_id, case_summary, final_diagnosis, recommended_exam_names.
    Returns a list of message lists (one per successfully completed case).
    """
    # State per case
    n = len(cases)
    # messages: what gets sent to teacher (user/assistant turns, NO system)
    messages: list[list[dict]] = []
    # full_trajectory: the final output (same as messages but populated)
    full_trajectory: list[list[dict]] = [[] for _ in range(n)]
    # past_events: list of (exam_name, result) for DiagGym context
    past_events: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    # is_first_turn: track first turn for physical exam shortcut
    is_first_turn: list[bool] = [True] * n
    # active: indices of cases still running
    active: list[int] = list(range(n))
    # completed trajectories (index -> message list)
    completed: dict[int, list[dict]] = {}
    # failed (index -> True)
    failed: dict[int, bool] = {}

    # Initialize first user message for each case
    for i, case in enumerate(cases):
        first_user = {"role": "user", "content": case["case_summary"]}
        messages.append([first_user])

    for turn in range(MAX_TURNS):
        if not active:
            break

        # Collect messages for active cases
        active_messages = [messages[i] for i in active]
        try:
            responses = batch_generate(llm, tokenizer, active_messages)
        except Exception as exc:
            print(f"[ERROR] Teacher batch inference failed at turn {turn}: {exc}")
            for i in active:
                failed[i] = True
            break

        next_active: list[int] = []

        for idx, i in enumerate(active):
            response_text = responses[idx]
            case = cases[i]
            note_id = case["note_id"]
            ref_entry = ref_data.get(note_id, {})

            # Append assistant turn
            messages[i].append({"role": "assistant", "content": response_text})

            if is_final_diagnosis(response_text):
                # Case complete
                completed[i] = list(messages[i])
                continue

            # Extract exam request
            exam_name = parse_exam_request(response_text)
            if exam_name is None:
                # No valid exam request and no final diagnosis — treat as done
                # (use whatever the agent produced so far)
                completed[i] = list(messages[i])
                continue

            # Get exam result
            exam_result: str
            if is_first_turn[i]:
                is_first_turn[i] = False
                # Check reformat_physical_exam first
                phys_result = lookup_physical_exam(
                    exam_name, ref_entry.get("reformat_physical_exam", [])
                )
                if phys_result is not None:
                    exam_result = phys_result
                else:
                    # Fall back to DiagGym API
                    generator_context = (
                        ref_entry.get("text", "")
                        + "\n\nFinal Diagnosis:\n"
                        + ref_entry.get("discharge_diagnosis", "")
                    )
                    exam_result = query_diaggym(
                        diaggym_client, generator_context, past_events[i], exam_name
                    )
            else:
                generator_context = (
                    ref_entry.get("text", "")
                    + "\n\nFinal Diagnosis:\n"
                    + ref_entry.get("discharge_diagnosis", "")
                )
                exam_result = query_diaggym(
                    diaggym_client, generator_context, past_events[i], exam_name
                )

            past_events[i].append((exam_name, exam_result))

            # Append exam result as next user turn
            messages[i].append({"role": "user", "content": exam_result})
            next_active.append(i)

        active = next_active

    # Cases still active after MAX_TURNS: mark as completed with whatever we have
    for i in active:
        if i not in completed and i not in failed:
            completed[i] = list(messages[i])

    # Build result list in original order
    result: list[list[dict]] = []
    for i in range(n):
        if i in completed:
            result.append(completed[i])
        # failed cases are silently dropped

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading diagagent_data ...")
    with open(DIAGAGENT_DATA_PATH) as f:
        diagagent_data: dict[str, dict] = json.load(f)

    print("Loading diaggym_filtered ref data ...")
    with open(DIAGGYM_REF_DATA_PATH) as f:
        ref_data: dict[str, dict] = json.load(f)

    # Resume: load already completed note_ids
    completed_note_ids: set[str] = set()
    existing_trajectories: list[list[dict]] = []
    if os.path.exists(OUT_PATH):
        print(f"Resuming from existing output: {OUT_PATH}")
        with open(OUT_PATH) as f:
            existing_trajectories = json.load(f)
        # We can't reliably map trajectories back to note_ids from message content alone,
        # so we store note_ids as a sidecar; if not present, skip resume
        sidecar_path = OUT_PATH + ".ids"
        if os.path.exists(sidecar_path):
            with open(sidecar_path) as f:
                completed_note_ids = set(json.load(f))
            print(f"  Already completed: {len(completed_note_ids)}")

    # Select cases to process
    all_note_ids = list(diagagent_data.keys())
    pending_note_ids = [nid for nid in all_note_ids if nid not in completed_note_ids]
    pending_note_ids = pending_note_ids[:N_CASES]
    print(f"Cases to process: {len(pending_note_ids)}")

    if not pending_note_ids:
        print("Nothing to do.")
        return

    # Build case list
    cases: list[dict] = []
    for nid in pending_note_ids:
        entry = diagagent_data[nid]
        cases.append({
            "note_id": nid,
            "case_summary": entry["case_summary"],
            "final_diagnosis": entry["final_diagnosis"],
            "recommended_exam_names": entry["recommended_exam_names"],
        })

    # Initialize DiagGym client
    from openai import OpenAI
    diaggym_client = OpenAI(api_key="None", base_url=DIAGGYM_API_BASE)

    # Initialize teacher LLM
    print("Initializing teacher LLM ...")
    llm = build_teacher_llm()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_PATH, use_fast=True)

    # Process in batches (for progress tracking)
    BATCH_SIZE = TEACHER_BATCH_SIZE
    all_new_trajectories: list[list[dict]] = []
    all_new_ids: list[str] = []

    n_total = len(cases)
    for batch_start in range(0, n_total, BATCH_SIZE):
        batch_cases = cases[batch_start: batch_start + BATCH_SIZE]
        batch_ids = [c["note_id"] for c in batch_cases]

        try:
            batch_trajectories = generate_trajectories(
                batch_cases, ref_data, llm, tokenizer, diaggym_client
            )
            all_new_trajectories.extend(batch_trajectories)
            all_new_ids.extend(batch_ids[: len(batch_trajectories)])
        except Exception as exc:
            print(f"[ERROR] Batch starting at {batch_start} failed: {exc}")
            # Continue with next batch

        n_done = batch_start + len(batch_cases)
        if n_done % 50 == 0 or n_done >= n_total:
            print(f"Progress: {n_done}/{n_total} cases processed")

        # Incremental save every 50 cases
        if n_done % 50 == 0 or n_done >= n_total:
            combined_trajectories = existing_trajectories + all_new_trajectories
            combined_ids = list(completed_note_ids) + all_new_ids
            with open(OUT_PATH, "w") as f:
                json.dump(combined_trajectories, f, ensure_ascii=False)
            sidecar_path = OUT_PATH + ".ids"
            with open(sidecar_path, "w") as f:
                json.dump(combined_ids, f)

    print(f"\nDone. Total trajectories: {len(existing_trajectories) + len(all_new_trajectories)}")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()

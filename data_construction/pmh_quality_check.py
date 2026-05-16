"""
PMH Leakage Detection Quality Check
Compares: Qwen2.5-7B (original) vs Rule-based vs GPT-5.5
Samples 150 removed + 150 kept records from diaggym pipeline.
"""
import json, random, re, time
from openai import OpenAI
from collections import Counter

FILTERED_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json"
RAW_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_with_events.json"
OUT_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/pmh_quality_check_results.json"

PROXY_BASE = "http://127.0.0.1:8317/v1"
PROXY_KEY = "sk-1IUr4p45Sz8z5feq35BeWsNeeUz3lhdhUjUicCcf1fNCq"
MODEL = "gpt-5.5"

PMH_SYSTEM = (
    "You are a highly knowledgeable and detail-oriented medical expert. "
    "Your task is to analyze and compare the provided discharge diagnoses with the patient's "
    "past medical history to determine whether any of the diagnoses in the discharge diagnoses "
    "are explicitly mentioned in the past medical history. "
    "Just output Yes or No without any other word."
)

def rule_check(dx: str, pmh: str) -> bool:
    """Simple substring matching: split DX into lines, check each in PMH."""
    pmh_lower = pmh.lower()
    tokens = re.split(r'[\n\r\d\.\:\-\;]', dx)
    for tok in tokens:
        tok = tok.strip().lower()
        # skip very short tokens and common noise
        if len(tok) < 6:
            continue
        if tok in pmh_lower:
            return True
    return False

def gpt_check(client: OpenAI, dx: str, pmh: str, retries: int = 3) -> str:
    prompt = (
        f"INPUT DATA:\n"
        f"Discharge Diagnoses: {dx}\n"
        f"Past Medical History: {pmh}\n\n"
        f"OUTPUT FORMAT:\nYes/No"
    )
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": PMH_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=4,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                return f"ERROR:{e}"
    return "ERROR"

def main():
    print("Loading data...")
    with open(RAW_PATH) as f:
        raw = json.load(f)
    with open(FILTERED_PATH) as f:
        filtered_ids = set(json.load(f).keys())

    removed_ids = [k for k in raw if k not in filtered_ids]
    kept_ids = list(filtered_ids)
    print(f"  Total raw: {len(raw)}, kept: {len(kept_ids)}, removed: {len(removed_ids)}")

    random.seed(42)
    sample_removed = random.sample(removed_ids, 150)  # Qwen said Yes
    sample_kept = random.sample(kept_ids, 150)         # Qwen said No

    client = OpenAI(api_key=PROXY_KEY, base_url=PROXY_BASE)

    results = []
    for i, (nid, qwen_yes) in enumerate(
        [(nid, True) for nid in sample_removed] + [(nid, False) for nid in sample_kept]
    ):
        rec = raw[nid]
        dx = rec["discharge_diagnosis"]
        pmh = rec["past_medical_history"]

        rule_yes = rule_check(dx, pmh)
        gpt_raw = gpt_check(client, dx, pmh)
        gpt_yes = gpt_raw.strip().lower().startswith("yes")

        results.append({
            "note_id": nid,
            "qwen_yes": qwen_yes,
            "rule_yes": rule_yes,
            "gpt_yes": gpt_yes,
            "gpt_raw": gpt_raw,
            "dx": dx[:200],
            "pmh": pmh[:300],
        })

        if (i + 1) % 30 == 0:
            done = i + 1
            q_r = sum(1 for r in results if r["qwen_yes"] == r["rule_yes"])
            q_g = sum(1 for r in results if r["qwen_yes"] == r["gpt_yes"])
            r_g = sum(1 for r in results if r["rule_yes"] == r["gpt_yes"])
            print(f"  [{done}/300] Qwen==Rule: {q_r}/{done} | Qwen==GPT: {q_g}/{done} | Rule==GPT: {r_g}/{done}")

    # Save raw results
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # --- Summary ---
    total = len(results)
    removed_results = [r for r in results if r["qwen_yes"]]   # 150
    kept_results = [r for r in results if not r["qwen_yes"]]  # 150

    def agreement(a_key, b_key):
        n = sum(1 for r in results if r[a_key] == r[b_key])
        return n, n / total

    q_r_n, q_r_pct = agreement("qwen_yes", "rule_yes")
    q_g_n, q_g_pct = agreement("qwen_yes", "gpt_yes")
    r_g_n, r_g_pct = agreement("rule_yes", "gpt_yes")

    print("\n" + "="*60)
    print("QUALITY CHECK RESULTS (300 samples: 150 removed + 150 kept)")
    print("="*60)
    print(f"Qwen7B vs Rule-based : {q_r_n}/300 agree ({q_r_pct:.1%})")
    print(f"Qwen7B vs GPT-5.5    : {q_g_n}/300 agree ({q_g_pct:.1%})")
    print(f"Rule   vs GPT-5.5    : {r_g_n}/300 agree ({r_g_pct:.1%})")

    # Among Qwen=Yes (removed), what do others say?
    r_yes_gpt_yes = sum(1 for r in removed_results if r["gpt_yes"])
    r_yes_rule_yes = sum(1 for r in removed_results if r["rule_yes"])
    print(f"\nAmong 150 Qwen=Yes (removed):")
    print(f"  GPT-5.5 also Yes : {r_yes_gpt_yes}/150 ({r_yes_gpt_yes/150:.1%})")
    print(f"  Rule    also Yes : {r_yes_rule_yes}/150 ({r_yes_rule_yes/150:.1%})")

    # Among Qwen=No (kept), what do others say?
    k_no_gpt_yes = sum(1 for r in kept_results if r["gpt_yes"])
    k_no_rule_yes = sum(1 for r in kept_results if r["rule_yes"])
    print(f"\nAmong 150 Qwen=No (kept):")
    print(f"  GPT-5.5 says Yes : {k_no_gpt_yes}/150 ({k_no_gpt_yes/150:.1%})  ← potential false negatives")
    print(f"  Rule    says Yes : {k_no_rule_yes}/150 ({k_no_rule_yes/150:.1%})")

    # Show disagreement examples (Qwen != GPT)
    disagree = [r for r in results if r["qwen_yes"] != r["gpt_yes"]]
    print(f"\nDisagreements (Qwen vs GPT): {len(disagree)}/300")
    print("\nSample disagreements (up to 8):")
    for r in disagree[:8]:
        qwen_lbl = "Yes(removed)" if r["qwen_yes"] else "No(kept)"
        gpt_lbl = "Yes" if r["gpt_yes"] else "No"
        print(f"\n  [{r['note_id']}] Qwen={qwen_lbl} | GPT={gpt_lbl} | Rule={'Yes' if r['rule_yes'] else 'No'}")
        print(f"  DX : {r['dx'][:120]}")
        print(f"  PMH: {r['pmh'][:150]}")

    print(f"\nFull results saved to: {OUT_PATH}")

if __name__ == "__main__":
    main()

"""
Gemini 3.1 Pro PMH质检 — 复用已有300条样本，对比 Qwen7B / GPT-5.5 / Gemini-3.1-Pro
"""
import json, time, itertools
from urllib.request import urlopen, Request
from urllib.parse import urlencode

RESULTS_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/pmh_quality_check_results.json"
OUT_PATH     = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/pmh_gemini_check_results.json"
RAW_PATH     = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_with_events.json"

GEMINI_MODEL = "gemini-3.1-pro-preview"
PROXY = "http://172.31.22.23:15001"
API_KEYS = [
    "AIzaSyAPR-DrSzokWvzR3xPK2AU2YSQHDDGN3rk",
    "AIzaSyCzMJeajHkIXnBU6qoQMY4pvuClIuuhHr0",
    "AIzaSyDvO8QqlW0LZgLf96dneQ8HvOCqw-fN-Mg",
    "AIzaSyBg1PpBDW6UdnD0bg7uf_JuNNJat11drsc",
    "AIzaSyCPapfkgqK0TEpAlb1GCZUBIC1MXENYOKg",
    "AIzaSyB6s6yyvlfqswWX3s-AIfX35cH6UhPBCyY",
    "AIzaSyC9R1K8v0Mh-6EX6qx8j1zT47LTUfDswn0",
    "AIzaSyALZujTmw4sBNEy77x-D0hXxElJnnKhWg8",
]

PMH_SYSTEM = (
    "You are a highly knowledgeable and detail-oriented medical expert. "
    "Your task is to analyze and compare the provided discharge diagnoses with the patient's "
    "past medical history to determine whether any of the diagnoses in the discharge diagnoses "
    "are explicitly mentioned in the past medical history. "
    "Just output Yes or No without any other word."
)

key_cycle = itertools.cycle(API_KEYS)

import urllib.request
proxy_handler = urllib.request.ProxyHandler({"https": PROXY, "http": PROXY})
opener = urllib.request.build_opener(proxy_handler)

def gemini_check(dx: str, pmh: str, retries: int = 3) -> str:
    prompt = f"INPUT DATA:\nDischarge Diagnoses: {dx}\nPast Medical History: {pmh}\n\nOUTPUT FORMAT:\nYes/No"
    body = json.dumps({
        "system_instruction": {"parts": [{"text": PMH_SYSTEM}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 500, "temperature": 0.0}
    }).encode()
    for attempt in range(retries):
        key = next(key_cycle)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={key}"
        try:
            req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            resp = opener.open(req, timeout=30)
            d = json.loads(resp.read())
            c = d["candidates"][0]["content"]
            if c.get("parts"):
                return c["parts"][0]["text"].strip()
            return "EMPTY"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                return f"ERROR:{str(e)[:40]}"
    return "ERROR"

def main():
    print("Loading existing 300-sample results...")
    with open(RESULTS_PATH) as f:
        samples = json.load(f)
    print(f"  {len(samples)} samples loaded")

    results = []
    for i, s in enumerate(samples):
        dx  = s["dx"]
        pmh = s["pmh"]
        raw = gemini_check(dx, pmh)
        gemini_yes = raw.strip().lower().startswith("yes")
        results.append({**s, "gemini_yes": gemini_yes, "gemini_raw": raw})

        if (i + 1) % 30 == 0:
            done = i + 1
            q_g3 = sum(1 for r in results if r["qwen_yes"] == r["gemini_yes"])
            g5_g3 = sum(1 for r in results if r["gpt_yes"]  == r["gemini_yes"])
            print(f"  [{done}/300] Qwen==Gemini: {q_g3}/{done} | GPT-5.5==Gemini: {g5_g3}/{done}")

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # --- Final summary ---
    total = len(results)
    removed = [r for r in results if r["qwen_yes"]]   # 150 Qwen=Yes
    kept    = [r for r in results if not r["qwen_yes"]] # 150 Qwen=No

    def ag(a, b):
        n = sum(1 for r in results if r[a] == r[b])
        return n, n/total

    q_g5,  _ = ag("qwen_yes", "gpt_yes")
    q_g3,  _ = ag("qwen_yes", "gemini_yes")
    g5_g3, _ = ag("gpt_yes",  "gemini_yes")

    print("\n" + "="*62)
    print("THREE-WAY COMPARISON (300 samples)")
    print("="*62)
    print(f"Qwen7B   vs GPT-5.5      : {q_g5}/300  ({q_g5/total:.1%})")
    print(f"Qwen7B   vs Gemini-3.1Pro: {q_g3}/300  ({q_g3/total:.1%})")
    print(f"GPT-5.5  vs Gemini-3.1Pro: {g5_g3}/300 ({g5_g3/total:.1%})")

    r_gem_yes = sum(1 for r in removed if r["gemini_yes"])
    k_gem_yes = sum(1 for r in kept    if r["gemini_yes"])
    r_gpt_yes = sum(1 for r in removed if r["gpt_yes"])
    k_gpt_yes = sum(1 for r in kept    if r["gpt_yes"])

    print(f"\n{'':25} {'GPT-5.5':>10} {'Gemini-3.1':>12}")
    print(f"{'Qwen=Yes (removed 150)':25} {r_gpt_yes:>10} {r_gem_yes:>12}  agree (precision)")
    print(f"{'Qwen=No  (kept 150)   ':25} {k_gpt_yes:>10} {k_gem_yes:>12}  say Yes (FN rate)")

    # All-three agree
    all3 = sum(1 for r in results if r["qwen_yes"] == r["gpt_yes"] == r["gemini_yes"])
    print(f"\nAll 3 models agree      : {all3}/300 ({all3/total:.1%})")

    # Disagreements among all three
    disagree3 = [r for r in results if not (r["qwen_yes"] == r["gpt_yes"] == r["gemini_yes"])]
    print(f"Any disagreement        : {len(disagree3)}/300")

    # Gemini unique disagreements vs Qwen (not caught by GPT either)
    only_gem_diff = [r for r in results if r["qwen_yes"] != r["gemini_yes"] and r["qwen_yes"] == r["gpt_yes"]]
    print(f"Gemini unique diff from Qwen (GPT agrees w/ Qwen): {len(only_gem_diff)}")

    print("\nSample disagreements (Qwen != Gemini, up to 6):")
    shown = 0
    for r in results:
        if r["qwen_yes"] != r["gemini_yes"] and shown < 6:
            print(f"\n  [{r['note_id']}] Qwen={'Yes' if r['qwen_yes'] else 'No'} | GPT={'Yes' if r['gpt_yes'] else 'No'} | Gemini={'Yes' if r['gemini_yes'] else 'No'}")
            print(f"  DX : {r['dx'][:120]}")
            print(f"  PMH: {r['pmh'][:150]}")
            shown += 1

    print(f"\nFull results: {OUT_PATH}")

if __name__ == "__main__":
    main()

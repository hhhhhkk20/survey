"""
Local model PMH quality check — three models sequentially.

Envs:
  diaggym (vllm 0.8.3 + transformers 4.51.3):  Doctor-R1, Qwen2.5-14B  [VLLM_USE_V1=0]
  cure    (vllm 0.7.3 + transformers 5.2.0) :  Qwen3.6-35B-A3B         [HF pipeline, no vllm]

Usage:
  # Orchestrate all (from any env, uses subprocess):
  python pmh_local_models_check.py

  # Single model worker (called by orchestrator):
  CUDA_VISIBLE_DEVICES=5        VLLM_USE_V1=0 /diaggym/python pmh_local_models_check.py --model doctor_r1
  CUDA_VISIBLE_DEVICES=2,5      VLLM_USE_V1=0 /diaggym/python pmh_local_models_check.py --model qwen14b
  CUDA_VISIBLE_DEVICES=1,2,5    /cure/python   pmh_local_models_check.py --model qwen35b_moe

  # Aggregate only:
  python pmh_local_models_check.py --aggregate-only
"""
import json, sys, os, gc, subprocess, argparse, time

GEMINI_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/pmh_gemini_check_results.json"
OUT_DIR     = "/ThetaAI/wenna/survey/diaggym_repro/data/processed"
FINAL_PATH  = f"{OUT_DIR}/pmh_all_models_results.json"

DIAGGYM_PY = "/ThetaAI/wenna/envs/diaggym/bin/python"
CURE_PY    = "/ThetaAI/wenna/envs/cure/bin/python"

PMH_SYSTEM = (
    "You are a highly knowledgeable and detail-oriented medical expert. "
    "Your task is to analyze and compare the provided discharge diagnoses with the patient's "
    "past medical history to determine whether any of the diagnoses in the discharge diagnoses "
    "are explicitly mentioned in the past medical history. "
    "Just output Yes or No without any other word."
)

MODELS = {
    "doctor_r1": {
        "path":      "/ThetaAI/lxt/models/Doctor-R1",
        "tp":        1,
        "gpus":      "5",       # 33.9 GB free, model ~16 GB BF16
        "mem_util":  0.40,
        "is_qwen3":  True,
        "backend":   "vllm",
        "python":    DIAGGYM_PY,
        "out":       f"{OUT_DIR}/pmh_doctor_r1_results.json",
    },
    "qwen14b": {
        "path":      "/ThetaAI/lmj/models/Qwen2.5-14B-Instruct",
        "tp":        1,
        "gpus":      "5",       # GPU5 has 33.9 GB free; tp=1 avoids cross-GPU OOM from training spikes
        "mem_util":  0.38,
        "is_qwen3":  False,
        "backend":   "vllm",
        "python":    DIAGGYM_PY,
        "out":       f"{OUT_DIR}/pmh_qwen14b_results.json",
    },
    "qwen35b_moe": {
        "path":      "/ThetaAI/lxt/models/Qwen3.6-35B-A3B",
        "tp":        3,
        "gpus":      "1,2,5",   # 27.5+29.3+33.9 GB free, model ~70 GB BF16
        "mem_util":  None,      # not used for pipeline backend
        "is_qwen3":  True,
        "backend":   "pipeline",
        "python":    CURE_PY,
        "out":       f"{OUT_DIR}/pmh_qwen35b_moe_results.json",
    },
}

# ─── VLLM backend ─────────────────────────────────────────────────────────────

def run_vllm(cfg: dict, samples: list):
    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)

    def build_prompt(dx: str, pmh: str) -> str:
        user_msg = (
            f"INPUT DATA:\nDischarge Diagnoses: {dx}\n"
            f"Past Medical History: {pmh}\n\nOUTPUT FORMAT:\nYes/No"
        )
        messages = [
            {"role": "system", "content": PMH_SYSTEM},
            {"role": "user",   "content": user_msg},
        ]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if cfg["is_qwen3"]:
            kwargs["enable_thinking"] = False
        return tokenizer.apply_chat_template(messages, **kwargs)

    prompts  = [build_prompt(s["dx"], s["pmh"]) for s in samples]
    llm = LLM(
        model=cfg["path"],
        tensor_parallel_size=cfg["tp"],
        gpu_memory_utilization=cfg["mem_util"],
        max_model_len=2048,
        enforce_eager=True,
        trust_remote_code=True,
        dtype="bfloat16",
    )
    params = SamplingParams(max_tokens=16, temperature=0.0, stop=["<|im_end|>", "\n\n"])
    t0 = time.time()
    outputs = llm.generate(prompts, params)
    print(f"  Inference: {time.time()-t0:.1f}s ({(time.time()-t0)/len(samples):.2f}s/sample)")
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [o.outputs[0].text.strip() for o in outputs]

# ─── Transformers pipeline backend ────────────────────────────────────────────

def run_pipeline(cfg: dict, samples: list):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"  Loading model via HF pipeline on device_map=auto ...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"],
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()

    BATCH = 8
    results = []
    t0 = time.time()
    for i in range(0, len(samples), BATCH):
        batch = samples[i:i+BATCH]
        prompts = []
        for s in batch:
            user_msg = (
                f"INPUT DATA:\nDischarge Diagnoses: {s['dx']}\n"
                f"Past Medical History: {s['pmh']}\n\nOUTPUT FORMAT:\nYes/No"
            )
            messages = [
                {"role": "system", "content": PMH_SYSTEM},
                {"role": "user",   "content": user_msg},
            ]
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            if cfg["is_qwen3"]:
                kwargs["enable_thinking"] = False
            prompts.append(tokenizer.apply_chat_template(messages, **kwargs))

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=2048).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for j, o in enumerate(out):
            input_len = enc["input_ids"].shape[1]
            gen = tokenizer.decode(o[input_len:], skip_special_tokens=True).strip()
            results.append(gen.split("\n")[0].strip())

        done = min(i + BATCH, len(samples))
        print(f"  [{done}/{len(samples)}]  elapsed {time.time()-t0:.0f}s")

    print(f"  Total: {time.time()-t0:.1f}s ({(time.time()-t0)/len(samples):.2f}s/sample)")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results

# ─── Single model worker ──────────────────────────────────────────────────────

def run_model(model_key: str):
    cfg = MODELS[model_key]
    key = model_key.replace("-", "_")
    yes_field = f"{key}_yes"
    raw_field  = f"{key}_raw"

    print(f"\n{'='*60}")
    print(f"Model : {model_key}  ({cfg['backend']})")
    print(f"Path  : {cfg['path']}")
    print(f"GPUs  : {cfg['gpus']}  tp={cfg['tp']}")
    print(f"{'='*60}")

    with open(GEMINI_PATH) as f:
        samples = json.load(f)
    print(f"  Loaded {len(samples)} samples")

    # Resume
    done_ids = set()
    done_map = {}
    if os.path.exists(cfg["out"]):
        with open(cfg["out"]) as f:
            prev = json.load(f)
        done_map = {r["note_id"]: r for r in prev if yes_field in r}
        done_ids = set(done_map.keys())
        print(f"  Resuming: {len(done_ids)} already done")

    todo = [s for s in samples if s["note_id"] not in done_ids]
    if not todo:
        print("  All done.")
        return

    # Run inference
    backend_fn = run_vllm if cfg["backend"] == "vllm" else run_pipeline
    raws = backend_fn(cfg, todo)

    # Merge
    new_results = list(done_map.values())
    for s, raw in zip(todo, raws):
        new_results.append({
            **s,
            yes_field: raw.lower().startswith("yes"),
            raw_field: raw,
        })

    with open(cfg["out"], "w") as f:
        json.dump(new_results, f, indent=2)
    print(f"  Saved {len(new_results)} → {cfg['out']}")

# ─── Orchestrator ─────────────────────────────────────────────────────────────

def orchestrate():
    this_script = os.path.abspath(__file__)
    for model_key, cfg in MODELS.items():
        print(f"\n{'#'*60}\n# {model_key} ({cfg['backend']})  GPUs={cfg['gpus']}\n{'#'*60}")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = cfg["gpus"]
        if cfg["backend"] == "vllm":
            env["VLLM_USE_V1"] = "0"
        ret = subprocess.call([cfg["python"], this_script, "--model", model_key], env=env)
        if ret != 0:
            print(f"  [WARN] {model_key} exited with code {ret}, skipping...")
    aggregate()

# ─── Aggregation ──────────────────────────────────────────────────────────────

def aggregate():
    print(f"\n{'='*65}\nAGGREGATING\n{'='*65}")
    with open(GEMINI_PATH) as f:
        base = {r["note_id"]: r for r in json.load(f)}

    for model_key, cfg in MODELS.items():
        key = model_key.replace("-", "_")
        yf  = f"{key}_yes"
        rf  = f"{key}_raw"
        if not os.path.exists(cfg["out"]):
            print(f"  [SKIP] {model_key}: no result file")
            continue
        with open(cfg["out"]) as f:
            for r in json.load(f):
                nid = r["note_id"]
                if nid in base and yf in r:
                    base[nid][yf] = r[yf]
                    base[nid][rf] = r.get(rf, "")
        print(f"  Merged: {model_key}")

    results = list(base.values())
    with open(FINAL_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {FINAL_PATH}")

    total = len(results)
    ALL_COLS = [
        ("qwen_yes",        "Qwen2.5-7B   "),
        ("gpt_yes",         "GPT-5.5      "),
        ("gemini_yes",      "Gemini-3.1   "),
        ("doctor_r1_yes",   "Doctor-R1-8B "),
        ("qwen14b_yes",     "Qwen2.5-14B  "),
        ("qwen35b_moe_yes", "Qwen3.6-35B  "),
    ]
    avail = [(k, n) for k, n in ALL_COLS if any(k in r for r in results)]

    print(f"\n{'='*65}")
    print(f"SIX-WAY PMH COMPARISON  ({total} samples: 150 removed + 150 kept)")
    print(f"{'='*65}")

    print(f"\n{'Model':20} {'vs GPT-5.5':>12}  {'vs Qwen7B':>10}")
    for key, name in avail:
        if key == "gpt_yes":
            continue
        sub = [r for r in results if key in r and "gpt_yes" in r]
        if not sub:
            continue
        n = len(sub)
        vg = sum(1 for r in sub if r.get(key) == r["gpt_yes"])
        vq = sum(1 for r in sub if r.get(key) == r["qwen_yes"])
        print(f"  {name:18} {vg:>5}/{n} ({vg/n:.1%})   {vq:>5}/{n} ({vq/n:.1%})")

    removed = [r for r in results if r.get("qwen_yes")]
    kept    = [r for r in results if not r.get("qwen_yes")]
    print(f"\n{'Model':20} {'Precision (Qwen=Yes→?)':>23}  {'FN rate (Qwen=No→Yes)':>22}")
    for key, name in avail:
        r_yes = sum(1 for r in removed if r.get(key))
        k_yes = sum(1 for r in kept    if r.get(key))
        rn, kn = len(removed), len(kept)
        if rn == 0 or kn == 0:
            continue
        print(f"  {name:18} {r_yes:>5}/{rn} ({r_yes/rn:.1%})              {k_yes:>5}/{kn} ({k_yes/kn:.1%})")

    valid = [r for r in results if all(k in r for k, _ in avail)]
    if valid:
        all_agree = sum(1 for r in valid if len({r[k] for k, _ in avail}) == 1)
        print(f"\nAll {len(avail)} models agree: {all_agree}/{len(valid)} ({all_agree/len(valid):.1%})")

# ─── Entry ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, choices=list(MODELS.keys()))
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
    elif args.model:
        run_model(args.model)
    else:
        orchestrate()

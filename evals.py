"""Before/after format-compliance evaluation for the JSON style fine-tune.

Modes:
  --base                       evaluate the un-fine-tuned model
  --adapter PATH               evaluate the model with the LoRA adapter applied
  --compare A.json B.json      compare two eval result files (deterministic,
                               no LLM judge)
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from checker import check

load_dotenv()
# Model weights under ./models, dataset caches under ./datasets.
os.environ.setdefault("HF_HOME", str(Path("models").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE", str(Path("datasets", "cache").resolve()))
# transformers 5 enables Hub kernels (e.g. liger, needs triton) by default;
# stay on the plain HF stack.
os.environ.setdefault("USE_HUB_KERNELS", "0")

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
GOLDEN_PATH = Path("datasets/golden.jsonl")
OUT_DIR = Path("out")
MAX_NEW_TOKENS = 512
# batch 8 measured 9.0 GB peak on the 12 GB 4070; 4 leaves room for the
# ~3 GB WDDM desktop overhead.
BATCH_SIZE = 4

REGRESSION_PROMPTS = [
    "2+2=",
    "List three prime numbers.",
    "Summarize: The Milky Way is a barred spiral galaxy.",
    "What is the capital of France?",
    "Write a haiku about rain.",
    "Translate to German: Good morning.",
    "Convert 5 km to miles.",
    "Explain what a prime number is in one sentence.",
    "Fix the bug: for i in range(10) print(i)",
    "What is 15% of 80?",
    "Name two HTTP status codes.",
    "Rewrite politely: Your code is garbage.",
]


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_model(adapter: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_batch(model, tokenizer, texts: list[str]) -> list[str]:
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for t in texts
    ]
    batch = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = batch["input_ids"].shape[1]
    out = model.generate(
        **batch,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return [
        tokenizer.decode(seq, skip_special_tokens=True).strip()
        for seq in out[:, input_len:]
    ]


def evaluate(model, tokenizer, items: list[dict], with_reference: bool) -> list[dict]:
    results: list[dict] = []
    for start in range(0, len(items), BATCH_SIZE):
        chunk = items[start : start + BATCH_SIZE]
        outputs = generate_batch(model, tokenizer, [it["input"] for it in chunk])
        for item, output in zip(chunk, outputs):
            ok, reasons = check(output)
            results.append(
                {
                    "input": item["input"],
                    "reference": item.get("reference") if with_reference else None,
                    "output": output,
                    "ok": ok,
                    "reasons": reasons,
                }
            )
        print(f"evaluated {start + len(chunk)}/{len(items)}")
    return results


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_eval(adapter: str | None) -> None:
    tag = "ft" if adapter else "base"
    golden = load_jsonl(GOLDEN_PATH)
    if limit := int(os.environ.get("EVAL_LIMIT", "0")):
        golden = golden[:limit]
    model, tokenizer = load_model(adapter)
    results = evaluate(model, tokenizer, golden, with_reference=True)
    compliance = sum(r["ok"] for r in results) / len(results)
    write_json(
        OUT_DIR / f"eval_{tag}.json",
        {"compliance": compliance, "results": results},
    )
    regression = evaluate(
        model,
        tokenizer,
        [{"input": p} for p in REGRESSION_PROMPTS],
        with_reference=False,
    )
    write_json(OUT_DIR / f"regression_{tag}.json", regression)
    print(f"{tag} compliance: {compliance:.3f} "
          f"({sum(r['ok'] for r in results)}/{len(results)})")


def compare(file_a: Path, file_b: Path) -> None:
    a = json.loads(file_a.read_text(encoding="utf-8"))
    b = json.loads(file_b.read_text(encoding="utf-8"))
    reasons_hist: dict[str, int] = {}
    for r in b["results"]:
        for reason in r["reasons"]:
            reasons_hist[reason] = reasons_hist.get(reason, 0) + 1
    report = {
        "base_compliance": a["compliance"],
        "ft_compliance": b["compliance"],
        "delta": b["compliance"] - a["compliance"],
        "ft_failure_reasons": reasons_hist,
    }
    write_json(OUT_DIR / "eval_report.json", report)
    print(f"base compliance: {a['compliance']:.3f}")
    print(f"ft   compliance: {b['compliance']:.3f}")
    print(f"delta:           {report['delta']:+.3f}")
    if reasons_hist:
        print("ft failure reasons:", json.dumps(reasons_hist, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", action="store_true",
                      help="evaluate the un-fine-tuned model")
    group.add_argument("--adapter", metavar="PATH",
                      help="evaluate the model with this LoRA adapter")
    group.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "FT_JSON"),
                       help="compare two eval result files")
    args = parser.parse_args()
    if args.compare:
        compare(Path(args.compare[0]), Path(args.compare[1]))
    else:
        run_eval(args.adapter)


if __name__ == "__main__":
    main()

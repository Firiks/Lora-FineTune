"""Synthetic distillation.

Strong teacher (OpenAI-compatible endpoint on the second workstation) turns
seed prose passages into JSON structured summaries per STYLE_SPEC; the
deterministic checker filters the outputs and the survivors are split into
disjoint golden/dev/train files for evaluation and QLoRA training.
"""

import concurrent.futures
import hashlib
import json
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from checker import STYLE_SPEC, check

load_dotenv()
# Dataset caches under ./datasets, model weights under ./models.
os.environ.setdefault("HF_HOME", str(Path("models").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE", str(Path("datasets", "cache").resolve()))

TEACHER_BASE_URL = os.environ.get("TEACHER_BASE_URL", "")
TEACHER_MODEL = os.environ.get("TEACHER_MODEL", "")
TEACHER_API_KEY = os.environ.get("TEACHER_API_KEY", "")
DISTILL_LIMIT = int(os.environ.get("DISTILL_LIMIT", "4500"))

OUT_DIR = Path("datasets")
ALL_PATH = OUT_DIR / "distilled_all.jsonl"
GOLDEN_PATH = OUT_DIR / "golden.jsonl"
DEV_PATH = OUT_DIR / "dev.jsonl"
TRAIN_PATH = OUT_DIR / "train.jsonl"

GOLDEN_N, DEV_N, TRAIN_N = 100, 150, 3000
MIN_LEN, MAX_LEN = 200, 1200


def load_seeds(n: int) -> list[str]:
    """Sample n distinct prose paragraphs as seed inputs."""
    from datasets import load_dataset

    paragraphs: list[str] = []
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        for block in ds["text"]:
            for para in block.split("\n\n"):
                para = " ".join(
                    line.strip() for line in para.splitlines() if line.strip()
                )
                if MIN_LEN <= len(para) <= MAX_LEN:
                    paragraphs.append(para)
    except Exception as exc:  # download/availability fallback per plan
        print(f"wikitext unavailable ({exc}); falling back to dolly contexts")
        ds = load_dataset("databricks/dolly-15k", split="train")
        for row in ds:
            ctx = (row.get("context") or "").strip()
            if MIN_LEN <= len(ctx) <= MAX_LEN:
                paragraphs.append(ctx)

    seen: set[str] = set()
    unique: list[str] = []
    for p in paragraphs:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    if len(unique) < n:
        raise SystemExit(f"only {len(unique)} seed paragraphs available")
    # Shuffle-then-slice keeps sampling prefix-stable: a smaller DISTILL_LIMIT
    # run is a subset of a later larger one (staged generation).
    random.seed(42)
    random.shuffle(unique)
    return unique[:n]


def teacher_generate(text: str) -> str:
    """One teacher completion; 'ERROR: ...' string on repeated failure."""
    body = json.dumps(
        {
            "model": TEACHER_MODEL,
            "temperature": 0.8,
            "max_tokens": 700,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": STYLE_SPEC},
                {"role": "user", "content": text},
            ],
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if TEACHER_API_KEY:
        headers["Authorization"] = f"Bearer {TEACHER_API_KEY}"

    last_error = "unknown"
    for _attempt in range(3):
        req = urllib.request.Request(
            f"{TEACHER_BASE_URL}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            # Long timeout: the teacher GPU is shared with other sessions
            # and distill requests may sit in its queue.
            with urllib.request.urlopen(req, timeout=600) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return payload["choices"][0]["message"]["content"]
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as exc:
            last_error = repr(exc)
    return f"ERROR: {last_error}"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    if not TEACHER_BASE_URL or not TEACHER_MODEL:
        raise SystemExit("TEACHER_BASE_URL and TEACHER_MODEL are not set — copy "
                         ".env.example to .env and fill them in")
    all_seeds = load_seeds(DISTILL_LIMIT)

    # Incremental append: finished generations survive a killed run, and a
    # later run reuses them instead of re-calling the teacher.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    cached_inputs: set[str] = set()
    if ALL_PATH.exists():
        dropped = 0
        for line in ALL_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            # A failed teacher call is not a result: drop it here so this run
            # regenerates that seed instead of skipping it forever.
            if row["output"].startswith("ERROR:"):
                dropped += 1
                continue
            rows.append(row)
            cached_inputs.add(row["input"])
        if dropped:
            print(f"dropping {dropped} cached teacher-error rows; they will be retried")
            write_jsonl(ALL_PATH, rows)
    seeds = [s for s in all_seeds if s not in cached_inputs]
    print(f"{len(all_seeds)} seed passages: reusing {len(all_seeds) - len(seeds)} "
          f"cached, generating {len(seeds)} via teacher ({TEACHER_BASE_URL})...")

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool, \
            ALL_PATH.open("a" if cached_inputs else "w",
                          encoding="utf-8") as all_fh:
        if seeds:
            futures = {pool.submit(teacher_generate, s): s for s in seeds}
            for fut in concurrent.futures.as_completed(futures):
                row = {"input": futures[fut], "output": fut.result()}
                rows.append(row)
                all_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                all_fh.flush()
                done += 1
                if done % 50 == 0 or done == len(seeds):
                    print(f"  {done}/{len(seeds)} done")

    good: list[dict] = []
    seen_inputs: set[str] = set()
    seen_outputs: set[str] = set()
    errors = 0
    for row in rows:
        if row["output"].startswith("ERROR:"):
            errors += 1
            continue
        if not check(row["output"])[0]:
            continue
        input_hash = hashlib.sha1(row["input"].encode("utf-8")).hexdigest()
        output_hash = hashlib.sha1(row["output"].encode("utf-8")).hexdigest()
        if input_hash in seen_inputs or output_hash in seen_outputs:
            continue
        seen_inputs.add(input_hash)
        seen_outputs.add(output_hash)
        good.append(row)

    print(f"filter pass: {len(good)}/{len(rows)} (teacher errors: {errors})")
    if len(good) < 3:
        raise SystemExit("not enough valid samples to split")

    random.seed(42)
    random.shuffle(good)
    if GOLDEN_PATH.exists():
        # Golden set is frozen once written: before/after evals stay
        # comparable, and golden inputs are excluded from dev/train so they
        # never leak into training.
        golden = [
            {"input": r["input"], "output": r["reference"]}
            for r in (json.loads(line) for line in
                      GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
                      if line.strip())
        ]
        golden_inputs = {r["input"] for r in golden}
        good = [r for r in good if r["input"] not in golden_inputs]
        print(f"golden kept frozen: {len(golden)} items; excluded from dev/train")
    else:
        # Sizes are the documented defaults, but a smoke run (DISTILL_LIMIT=20) has to
        # still produce three usable files, so scale down with the pool.
        golden_n = min(GOLDEN_N, max(1, len(good) // 20))
        golden = good[:golden_n]
        good = good[golden_n:]
    dev_n = min(DEV_N, max(1, len(good) // 15))
    dev = good[:dev_n]
    train = good[dev_n : dev_n + TRAIN_N]

    write_jsonl(
        GOLDEN_PATH,
        [{"input": r["input"], "reference": r["output"]} for r in golden],
    )

    def sft_rows(pairs: list[dict]) -> list[dict]:
        # TRL conversational prompt-completion format: prompt is masked
        # from the loss automatically.
        return [
            {
                "prompt": [{"role": "user", "content": r["input"]}],
                "completion": [{"role": "assistant", "content": r["output"]}],
            }
            for r in pairs
        ]

    write_jsonl(DEV_PATH, sft_rows(dev))
    write_jsonl(TRAIN_PATH, sft_rows(train))
    print(f"wrote golden={len(golden)} dev={len(dev)} train={len(train)}")


if __name__ == "__main__":
    main()

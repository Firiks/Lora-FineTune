"""Ship the fine-tune: merge the LoRA adapter into the base model and export a GGUF.

Stages, run in order; later stages are opt-in so a half-finished export can be resumed:

  merge    PeftModel.merge_and_unload() -> out/merged/            (bf16 HF checkpoint)
  verify   two checks on the *saved* merged checkpoint, against what evals.py already
           measured in out/eval_ft.json:
           numeric   teacher-force N reference completions through the merged model and
                     through base+adapter and compare per-position argmax. This is the
                     merge test, and it is immune to decoding chaos. bf16 is not
                     bit-exact, so even a correct merge differs a little: measured here,
                     98.5 % identical argmax over 963 positions, with 20/963 positions
                     sitting on a top-2 margin under 0.05 (near ties). Gate: >= 97 %.
           behaviour greedy-generate N golden prompts and require every output to be
                     valid under checker.check(). Text is NOT expected to equal the
                     adapter's: those near ties flip, so a correct merge can also flip a
                     checker verdict (observed here: one item went fail -> ok). The two
                     compliance rates are printed side by side, not gated on equality.
  gguf     llama.cpp convert_hf_to_gguf.py -> out/gguf/<name>-f16.gguf
  quant    llama-quantize -> out/gguf/<name>-<type>.gguf

The adapter is what ships by default (66 MB, loaded on top of the base model with
PeftModel.from_pretrained). Merge + GGUF is for running it on llama.cpp / Ollama /
llms where an adapter cannot be loaded. GGUF is one-way: you cannot continue
training from it, and its own Q4_K_M quantization is independent of the 4-bit
QLoRA training base — the merge is done against the full-precision base weights.

usage:
    uv run python export_gguf.py                     # merge + verify
    uv run python export_gguf.py --llama-cpp D:/llama.cpp            # + GGUF (f16)
    uv run python export_gguf.py --llama-cpp D:/llama.cpp --quant Q4_K_M
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# Model weights under ./models, dataset caches under ./datasets.
os.environ.setdefault("HF_HOME", str(Path("models").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE", str(Path("datasets", "cache").resolve()))
# transformers 5 enables Hub kernels (e.g. liger, needs triton) by default;
# stay on the plain HF stack.
os.environ.setdefault("USE_HUB_KERNELS", "0")

from checker import check  # noqa: E402
from evals import (  # noqa: E402  (module level only defines constants)
    GOLDEN_PATH,
    MAX_NEW_TOKENS,
    generate_batch,
    load_jsonl,
)

BATCH = 2  # merged bf16 4B on a 12 GB card: 2 sequences fit alongside the weights
MIN_ARGMAX_AGREEMENT = 0.97  # a correct bf16 merge measured 0.985 here; the wrong
                             # base model or a wrong alpha lands far below this


def dir_size(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return f"{total / 1e9:.2f} GB"


def base_model_id(adapter: Path) -> str:
    """The base the adapter was trained on, from its own config (no hardcoded model)."""
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    return config["base_model_name_or_path"]


def merge(adapter: Path, merged_dir: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    model_id = base_model_id(adapter)
    print(f"merging {adapter} into {model_id} (on CPU: merging allocates a second "
          f"copy of the weights, which does not fit next to them on a 12 GB GPU)")
    # No quantization_config here: QLoRA's 4-bit base is only a training-time
    # memory trick; ΔW must be added to full-precision weights.
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                device_map="cpu")
    model = PeftModel.from_pretrained(base, str(adapter))
    merged = model.merge_and_unload()   # not in-place: use the returned model
    merged.save_pretrained(str(merged_dir), safe_serialization=True,
                           max_shard_size="4GB")
    AutoTokenizer.from_pretrained(model_id).save_pretrained(str(merged_dir))
    copy_legacy_tokenizer_files(model_id, merged_dir)
    print(f"wrote {merged_dir} ({dir_size(merged_dir)})")


def copy_legacy_tokenizer_files(model_id: str, merged_dir: Path) -> None:
    """llama.cpp's converter takes the vocabulary from vocab.json + merges.txt for
    GPT-2-style BPE (Qwen3 included); transformers 5 only writes tokenizer.json, so
    fetch the legacy files from the base repo. (The converter first *tries*
    sentencepiece and falls back on FileNotFoundError, which is also why
    sentencepiece must be importable — see pyproject dependencies.)"""
    from huggingface_hub import hf_hub_download

    for name in ("vocab.json", "merges.txt"):
        try:
            src = Path(hf_hub_download(model_id, name))
        except Exception as exc:
            print(f"note: could not fetch {name} from {model_id}: {exc!r} — the GGUF "
                  f"conversion will fail on the vocabulary step unless those files "
                  f"are already in {merged_dir}")
            continue
        shutil.copyfile(src, merged_dir / name)
        print(f"copied {name} into {merged_dir} (needed by convert_hf_to_gguf.py)")


def common_prefix(a: str, b: str) -> int:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


def _load_merged(merged_dir: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(str(merged_dir), dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir))
    tokenizer.padding_side = "left"  # required for correct batched decoding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _free(model) -> None:
    import torch

    del model
    torch.cuda.empty_cache()


def _teacher_logits(model, tokenizer, texts: list[str]) -> list:
    """Per-position logits (fp32, on CPU) for each teacher-forced text."""
    import torch

    out = []
    for text in texts:
        enc = {k: v.to(model.device)
               for k, v in tokenizer(text, return_tensors="pt",
                                     add_special_tokens=False).items()}
        with torch.no_grad():
            out.append(model(**enc).logits[0].float().cpu())
    return out


def _argmax_compare(a: list, b: list) -> tuple[float, int, int, float]:
    agree = total = 0
    max_diff = 0.0
    for la, lb in zip(a, b):
        n = min(la.shape[0], lb.shape[0])
        agree += int((la[:n].argmax(-1) == lb[:n].argmax(-1)).sum())
        total += n
        max_diff = max(max_diff, float((la[:n] - lb[:n]).abs().max()))
    return (agree / total if total else 1.0), agree, total, max_diff


def verify(merged_dir: Path, adapter: Path, n: int) -> bool:
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    golden = load_jsonl(GOLDEN_PATH)[:n]
    expected: dict[str, str] = {}
    eval_path = Path("out/eval_ft.json")
    if eval_path.exists():
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        expected = {r["input"]: r["output"] for r in data["results"]}

    model, tokenizer = _load_merged(merged_dir)

    # 1. behaviour: the merged checkpoint alone must still satisfy the checker.
    ok_count = 0
    ref_ok_count = 0
    generated = []
    for start in range(0, len(golden), BATCH):
        chunk = golden[start : start + BATCH]
        outputs = generate_batch(model, tokenizer, [it["input"] for it in chunk])
        for idx, (item, output) in enumerate(zip(chunk, outputs)):
            ok, reasons = check(output)
            ok_count += ok
            ref = expected.get(item["input"])
            ref_ok = check(ref)[0] if ref is not None else None
            ref_ok_count += bool(ref_ok)
            generated.append({"input": item["input"], "output": output, "ok": ok,
                              "reasons": reasons,
                              "adapter_ok": ref_ok,
                              "shared_prefix": common_prefix(output, ref)
                              if ref is not None else None})
            shared = common_prefix(output, ref) if ref is not None else -1
            print(f"  {start + idx + 1}: merged_ok={'yes' if ok else reasons} "
                  f"adapter_ok={ref_ok} shared_prefix={shared}/{len(ref or '')}")
    total = len(golden)
    Path("out/merged_verify.json").write_text(
        json.dumps({"model": str(merged_dir),
                    "merged_compliance": ok_count / total,
                    "adapter_compliance_on_same_items": ref_ok_count / total,
                    "results": generated},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"compliance on these {total} items: merged {ok_count}/{total} "
          f"vs adapter {ref_ok_count}/{total} (differences come from bf16 rounding "
          f"flipping near-tie tokens, so they are reported, not gated)")

    # 2. numeric: the merge must be mathematically equivalent to base+adapter.
    agreement = None
    if expected:
        texts = [
            tokenizer.apply_chat_template([{"role": "user", "content": it["input"]}],
                                          tokenize=False, add_generation_prompt=True)
            + expected[it["input"]]
            for it in golden if it["input"] in expected
        ]
        merged_logits = _teacher_logits(model, tokenizer, texts)
        _free(model)
        base = AutoModelForCausalLM.from_pretrained(base_model_id(adapter),
                                                    dtype=torch.bfloat16,
                                                    device_map="cuda").eval()
        peft_model = PeftModel.from_pretrained(base, str(adapter)).eval()
        adapter_logits = _teacher_logits(peft_model, tokenizer, texts)
        _free(peft_model)
        agreement = _argmax_compare(merged_logits, adapter_logits)
        ratio, agree, pos, max_diff = agreement
        print(f"merge equivalence: argmax identical at {agree}/{pos} positions "
              f"({ratio:.4%}), max |Δlogit| {max_diff:.2f}")
    else:
        _free(model)
        print("skipped the numeric check (no out/eval_ft.json to compare against)")

    if ok_count != total:
        print("FAIL: the merged model produced output the checker rejects.")
        return False
    if agreement is not None and agreement[0] < MIN_ARGMAX_AGREEMENT:
        print(f"FAIL: merge is not equivalent to base+adapter "
              f"({agreement[0]:.2%} < {MIN_ARGMAX_AGREEMENT:.0%}). Wrong base model, "
              f"wrong adapter, or the merge was done on quantized weights.")
        return False
    return True


def find_convert(llama_cpp: Path) -> Path | None:
    candidate = llama_cpp / "convert_hf_to_gguf.py"
    return candidate if candidate.is_file() else None


def to_gguf(merged_dir: Path, gguf_dir: Path, llama_cpp: Path, name: str) -> Path:
    script = find_convert(llama_cpp)
    if script is None:
        print(f"{llama_cpp} has no convert_hf_to_gguf.py — that script lives in the "
              f"llama.cpp source tree, not in a release binary archive.\n"
              f"  git clone --depth 1 https://github.com/ggml-org/llama.cpp <dir>\n"
              f"then rerun with --llama-cpp <dir>.")
        raise SystemExit(2)
    if importlib.util.find_spec("gguf") is None:
        print("the 'gguf' package is missing — run `uv sync` (pyproject pins a version "
              "new enough for the converter)")
        raise SystemExit(2)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    out = (gguf_dir / f"{name}-f16.gguf").resolve()
    cmd = [sys.executable, str(script), "--outtype", "f16", "--outfile", str(out),
           str(merged_dir.resolve())]
    print("running:", " ".join(cmd))
    # No cwd override: the converter takes absolute paths, and Python puts the
    # script's own directory on sys.path, so its sibling imports still resolve.
    subprocess.run(cmd, check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB)")
    return out


def quantize(f16: Path, gguf_dir: Path, llama_cpp: Path, name: str, qtype: str) -> Path:
    exe = next((p for p in (llama_cpp / "llama-quantize.exe", llama_cpp / "llama-quantize",
                            _which("llama-quantize.exe"), _which("llama-quantize")) if p),
               None)
    if exe is None:
        print("llama-quantize not found; download a release build or pass --llama-cpp "
              "pointing at a build/bin directory.")
        raise SystemExit(2)
    out = gguf_dir / f"{name}-{qtype}.gguf"
    print("running:", exe, f16, out, qtype)
    subprocess.run([str(exe), str(f16), str(out), qtype], check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB)")
    return out


def _which(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(found) if found else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", default="out/adapter", type=Path)
    parser.add_argument("--merged-dir", default="out/merged", type=Path)
    parser.add_argument("--gguf-dir", default="out/gguf", type=Path)
    parser.add_argument("--llama-cpp", type=Path,
                       default=Path(os.environ.get("LLAMA_CPP_DIR", "llama.cpp")),
                       help="llama.cpp source (convert) and/or build dir (quantize)")
    parser.add_argument("--quant", metavar="TYPE",
                       help="also write a quantized GGUF, e.g. Q4_K_M")
    parser.add_argument("--verify", type=int, default=5,
                       help="golden items to re-score and logit-check (0 to skip)")
    parser.add_argument("--skip-merge", action="store_true",
                       help="reuse an existing --merged-dir")
    args = parser.parse_args()

    if not (args.adapter / "adapter_config.json").is_file():
        raise SystemExit(f"no adapter at {args.adapter} — train first (train.py)")
    name = f"{base_model_id(args.adapter).split('/')[-1]}-ft"

    if not args.skip_merge:
        merge(args.adapter, args.merged_dir)
    if args.verify:
        if not verify(args.merged_dir, args.adapter, args.verify):
            raise SystemExit("merged model does not match the evaluated adapter, "
                             "not exporting")
    if args.llama_cpp.is_dir():
        f16 = to_gguf(args.merged_dir, args.gguf_dir, args.llama_cpp, name)
        if args.quant:
            quantize(f16, args.gguf_dir, args.llama_cpp, name, args.quant)
    elif args.llama_cpp != Path("llama.cpp"):
        raise SystemExit(f"{args.llama_cpp} is not a directory")
    else:
        print("skipped GGUF export (no --llama-cpp / LLAMA_CPP_DIR given)")


if __name__ == "__main__":
    main()

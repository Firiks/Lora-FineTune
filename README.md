# LoRA / QLoRA fine-tuning of Qwen3-4B for a strict-JSON output task

A small, complete fine-tuning project: distil an output **format** from a teacher LLM into a
dataset, train a LoRA adapter on a consumer GPU, then prove with a deterministic checker
(no LLM judge) that the fine-tune worked.

Task: rewrite any prose paragraph as exactly one JSON object
`{"title", "summary", "key_points", "entities"}` with hard bounds on lengths and array sizes.
The base model produces that 0 times out of 100. After fine-tuning: 95 out of 100.

:::stats
0.000 → 0.950 · format compliance, 100 held-out items
0/12 → 11/12 · off-domain regression prompts still answered correctly
33 M · trainable params (0.8 % of the model), 66 MB adapter
47 min · 3000 samples × 2 epochs, RTX 4070 12 GB (11.8 GB peak)
:::

```mermaid
flowchart LR
  seed[wikitext paragraphs] -->|teacher API| distill[distill.py]
  distill -->|checker.py filter| data[datasets/golden+dev+train.jsonl]
  data --> train[train.py QLoRA]
  train --> adapter[out/adapter]
  data --> eval[evals.py]
  adapter --> eval
  eval --> report[out/eval_report.json base vs ft]
  adapter --> ship[export_gguf.py]
```

## Run it

Order matters: `--base` is the *before* measurement and has to be taken before you overwrite
anything. Every command below was run in this repo; the shown output is its real output
(the teacher host is redacted).

```bash
uv sync
cp .env.example .env      # fill in TEACHER_BASE_URL / TEACHER_MODEL / TEACHER_API_KEY
```

1 · check the format checker itself — no GPU, no network:

```bash
uv run python checker.py
```
```
checker self-test OK
```

2 · smoke the whole data path first (20 teacher calls, ~3 min):

```bash
DISTILL_LIMIT=20 uv run python distill.py
```
```
20 seed passages: reusing 0 cached, generating 20 via teacher (http://<teacher-host>:8080/v1)...
  20/20 done
filter pass: 18/20 (teacher errors: 0)
wrote golden=1 dev=1 train=16
```

3 · full dataset (hours). Resumable: completions are appended to
`datasets/distilled_all.jsonl`, so a crashed run continues where it stopped, and failed
generations are regenerated rather than cached:

```bash
uv run python distill.py          # DISTILL_LIMIT default 4500
```
```
4500 seed passages: reusing 3399 cached, generating 1101 via teacher ...
filter pass: 4397/4500 (teacher errors: 0)
golden kept frozen: 100 items; excluded from dev/train
wrote golden=100 dev=150 train=3000
```

4 · measure the base model **before** training:

```bash
uv run python evals.py --base     # -> out/eval_base.json
```
```
base compliance: 0.000 (0/100)
```

5 · train (to see the loop quickly: `TRAIN_LIMIT=100 TRAIN_EPOCHS=1 uv run python train.py`):

```bash
uv run python train.py
```
```
{'eval_loss': '0.4714', 'eval_runtime': '51.38', ..., 'eval_mean_token_accuracy': '0.8525', ...}
{'train_runtime': '2836', 'train_samples_per_second': '2.116', 'train_loss': '0.4433', 'epoch': '2'}
```

6 · measure the fine-tune and the delta:

```bash
uv run python evals.py --adapter out/adapter    # -> out/eval_ft.json, out/regression_ft.json
uv run python evals.py --compare out/eval_base.json out/eval_ft.json
```
```
ft compliance: 0.950 (95/100)
base compliance: 0.000
ft   compliance: 0.950
delta:           +0.950
ft failure reasons: {
  "key-points-count": 1,
  "entities-count": 4
}
```

7 · ship it as GGUF (needs a llama.cpp checkout; `--verify` is the merge test, see *Ship it*):

```bash
uv run python export_gguf.py --llama-cpp /path/to/llama.cpp --quant Q4_K_M
```
```
merge equivalence: argmax identical at 1873/1898 positions (98.6828%)
wrote out/gguf/Qwen3-4B-Instruct-2507-ft-Q4_K_M.gguf (2.50 GB)
```

## What you get from the repo, and what you have to produce

Only code is committed. Everything generated is gitignored, because it is large, machine-local
and — for the data — **specific to the teacher endpoint you point at**:

| Path | Where it comes from |
|---|---|
| `models/` | base weights, downloaded on first run (`HF_HOME` is set to this dir) |
| seed paragraphs | `datasets.load_dataset("Salesforce/wikitext")` at runtime, deterministic slice, cached in `datasets/cache/` — nothing to download by hand |
| `datasets/distilled_all.jsonl` | your teacher, filtered by `checker.py` |
| `datasets/{golden,dev,train}.jsonl` | split of the above; `golden.jsonl` is **frozen once written** so before/after numbers stay comparable |
| `out/` | adapter, checkpoints, eval JSONs, merged model, GGUFs |

So: the *method* and the checker reproduce anywhere; the exact `0.950` is a property of this
teacher + this golden set. If you want to compare against the numbers above, use the same
teacher model and keep `datasets/golden.jsonl` byte-identical (back it up before re-running
step 3, otherwise `--base` and `--adapter` measure different benchmarks).

Requirements: Python 3.12 + [uv](https://docs.astral.sh/uv/); NVIDIA GPU ≥12 GB to train
(11.8 GB peak measured) and ~8 GB of weights in VRAM for the bf16 inference in `evals.py`; ~8 GB
disk for the base model; any OpenAI-compatible `/v1/chat/completions` endpoint as teacher — on
another machine if you like, which is why it is an HTTP call and never competes with the GPU.

| `.env` key | meaning |
|---|---|
| `TEACHER_BASE_URL` | e.g. `http://192.168.0.2:8080/v1` |
| `TEACHER_MODEL` | model name for that endpoint |
| `TEACHER_API_KEY` | bearer token, may be empty for a local server |
| `DISTILL_LIMIT` | seed passages to distill (default 4500) |
| `TRAIN_LIMIT` | truncate `datasets/train.jsonl` to N rows |
| `TRAIN_EPOCHS` | epochs (default 2) |
| `EVAL_LIMIT` | truncate the golden set to N items |

`HF_HOME` / `HF_DATASETS_CACHE` are set inside the scripts with `os.environ.setdefault` — keep
those lines **above** the `transformers`/`datasets` imports or they do nothing.

### Smaller GPU or a different model

To change base model: `model_id` in `train.py:21` **and** `MODEL_ID` in `evals.py:27`, kept
identical (an adapter is meaningless on another base); `export_gguf.py` follows
`out/adapter/adapter_config.json` automatically. The base must be instruction-tuned — an adapter on
a completion-only model does not learn to answer a question. For less VRAM, in that order:
`per_device_train_batch_size=1` with `gradient_accumulation_steps` raised so the product stays 16
(`train.py:50`), `max_length=1024` (`train.py:55`; completions here are p95 1229 characters, so the
rest get truncated from the right), fewer samples via `TRAIN_LIMIT`, `r=8`.

## What LoRA and QLoRA actually do

Full fine-tuning of a 4 B model updates ~4 × 10⁹ weights: you need optimizer states for all of
them (Adam ≈ 2 fp32 copies) plus activations. LoRA freezes every weight $W$ and trains a low-rank
difference instead:

$$W' = W + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d,k)$$

$A$ is zero-initialised, so training starts at exactly the base model. Only $A$ and $B$ get
gradients and only they are saved (`out/adapter` = 66 MB). The scaling $\alpha/r$ is a free
knob: PEFT applies `lora_alpha / r`, so $\alpha=2r$ keeps the effective step size when you change
`r` (this repo: `r=16`, `lora_alpha=32`).

QLoRA = LoRA on a **4-bit** base model, so the frozen part costs ~0.5 byte/parameter instead of
2:

| flag (`train.py:24-26`) | what it does |
|---|---|
| `load_in_4bit=True, bnb_4bit_quant_type="nf4"` | NormalFloat4: 4-bit codebook shaped for normally-distributed weights |
| `bnb_4bit_use_double_quant=True` | quantize the quantization constants too (~0.37 bit/param saved) |
| `bnb_4bit_compute_dtype=torch.bfloat16` | dequantize on the fly, multiply in bf16 (`matmul_4bit`) — the stored tensor is never bf16 |
| `optim="paged_adamw_8bit"` (`train.py:54`) | optimizer states page out to CPU instead of OOMing |
| `gradient_checkpointing=True` | recompute activations in backward; ~⅓ of activation memory for ~20 % more time |

Consequence, and the reason this fits on a 12 GB card: gradients and optimizer states exist only
for the 33 M LoRA parameters; the 4 B quantized weights are read-only inputs.

## Parameters worth watching

Adapter capacity — all in `train.py:43`:

| knob | here | effect of moving it |
|---|---|---|
| `r` | 16 | capacity. Too low: loss plateaus high and the model can't hold the format on long inputs. Too high: overfits, adapter grows linearly. For a format task 8–32 is the whole useful range. |
| `lora_alpha` | 32 | update magnitude (PEFT uses `alpha/r`). Raising it acts like raising LR — the first thing to lower if loss oscillates. |
| `lora_dropout` | 0.05 | regularisation. 0 is fine on thousands of clean samples; raise only if dev loss rises before epoch 1 ends. |
| `target_modules` | all 7 projections | attention-only trains faster but teaches less; never touch the LM head or embeddings when the vocabulary is unchanged. |

Training — `train.py:48-56`:

| knob | here | effect |
|---|---|---|
| `learning_rate` | 2e-4 | LoRA tolerates far more than full FT (1e-5). 5e-5–3e-4 is the range; too high shows as a loss that spikes then plateaus above the starting point. |
| `per_device_train_batch_size` × `gradient_accumulation_steps` | 2 × 8 = 16 | **effective batch** is the product; the first number is only the VRAM knob. Small effective batch → noisy gradient, large → fewer steps per epoch. |
| `num_train_epochs` | 2 | see *Reading the output*: the dev-loss curve tells you when to stop, not a fixed number. |
| `warmup_steps` | 5 % of one epoch | without warmup, step 0 with a large LR produces a huge gradient spike (watch `grad_norm`). transformers 5 removed `warmup_ratio`, hence the manual computation at `train.py:53`. |
| `max_length` | 2048 (`train.py:55`) | samples longer than this are truncated **from the right**, which silently removes the end of the completion the model is supposed to learn. Set it above your data's p95 token length. |
| `bf16` | True | never fp16 for LoRA on Ampere+: fp16 needs loss scaling and loses small updates. |
| `eval_steps` / `save_steps` | 100 | without a dev set in `SFTConfig` you get a loss curve that always looks great. |

## Picking the dataset and the model

**A fine-tune changes the shape of the output, not the facts the model knows.** Ask which of the
two you need:

- *format / style / schema / brevity / language of the answer* → fine-tune. 100–500 clean
  examples already move it; this project's 136-sample interim adapter already satisfied the
  format on the probe set. Extra data buys reliability on inputs you have not shown it, not the
  format itself.
- *facts, domain knowledge, reasoning* → fine-tuning a 4 B model is the wrong tool; retrieval or a
  bigger model is usually better, and a LoRA will mostly learn to imitate the phrasing.

How the dataset here is built (`distill.py`), because the loop is the reusable part:

1. seed inputs from a public corpus (`Salesforce/wikitext`), sliced deterministically so the same
   `DISTILL_LIMIT` always yields the same passages;
2. ask the teacher for the target output, spec written out explicitly;
3. **accept an example only if a program checks it** — `checker.py` parses the JSON and verifies
   keys, lengths, array bounds. 4397/4500 passed (97.7 %), the 103 rejects are dropped: a clean
   training signal with no human or LLM review;
4. deduplicate on input *and* output hashes, then split.

Split rules that matter: `golden` (100) is never trained on and never regenerated; `golden` inputs
are excluded from `dev`/`train` so a leak cannot inflate the score; `dev` (150) is what
`SFTConfig` evaluates for the loss curve. All three sets are disjoint — verified by hash, not by
trust.

Sizing: if you write your own JSONL instead of distilling, `train.py` expects
`{"prompt": [{"role":"user",...}], "completion": [{"role":"assistant",...}]}` and `golden.jsonl`
expects `{"input": "...", "reference": "..."}` (the writers are `distill.py:214-232`).
Whatever you use: 1–3 k varied examples, every one machine-verified, is better than 20 k
uncollected ones.

## Reading the output: was the fine-tune a success?

During training (`out/train_full.log`, TRL prints the logs to stderr):

| signal | healthy here | what it means otherwise |
|---|---|---|
| `loss` | 1.36 → 0.34 | stays flat → LR too low / targets wrong; NaN → LR too high or fp16; spikes → batch too small or no warmup |
| `eval_loss` (dev) | 0.4889 → 0.4788 → 0.4729 → 0.4714, monotone | rising dev loss with falling train loss = overfitting; that is the epoch stop signal |
| train vs dev gap | 0.34 vs 0.47 | expected at this data size; a huge gap means memorising, not learning |
| `grad_norm` | 0.4–0.5 late | huge early values → no warmup or LR too high |
| `mean_token_accuracy` | 0.85 | useful proxy for "the completion is predictable" |

A smooth curve only proves optimisation. Whether the *task* was learned comes from the checker:

- **`delta: +0.950`** on 100 unseen items, measured on a frozen benchmark, is the headline. A
  delta is only valid if the base and fine-tuned evals ran on identical inputs — that is what
  "golden is frozen" guarantees, so check that before comparing numbers across runs.
- **Then look at the *kind* of remaining failure, not the percentage.** The report here prints
  `entities-count: 4`, `key-points-count: 1` and nothing else — every one of the 100 outputs is
  valid JSON with the right keys. So the fine-tune fully learned the schema; what is left is
  count *saturation* (the model hugs the upper bound of 8 entities and spills to 9 on
  entity-dense prose). That is a data/calibration limit, not a training failure, and it is why
  0.95 is the ceiling of this dataset rather than an under-trained result.
- **`out/regression_ft.json`** holds the off-domain prompts (arithmetic, translation, code,
  haiku). They are for reading by hand: a working LoRA answers them correctly but inside the
  trained JSON envelope. Here 11/12 correct; the 12th emitted a stray `{title: Guten Morgen}`
  before the real object on a German-translation prompt — format bleed, content still right.
- **Generalize or memorize?** Golden inputs are excluded from `dev`/`train` (0 overlap by hash), so
  95/100 on never-seen paragraphs is generalization. And if the delta had been +0.05, the fix is
  the data or the prompt — not more parameters.

## Ship it: merged model → GGUF

`export_gguf.py` does three stages: `merge` (`merge_and_unload()` folds `B·A` into bf16 weights
→ `out/merged/`, an ordinary HF checkpoint with no PEFT dependency), `verify`, then
`convert_hf_to_gguf.py` → `llama-quantize`.

```bash
uv run python export_gguf.py --llama-cpp /path/to/llama.cpp --quant Q4_K_M
```

Measured on this adapter: 7.6 GB bf16 HF dir → 8.05 GB f16 GGUF → **2.50 GB Q4_K_M**, and the
result served locally by `llama-server` produced checker-valid JSON for 5/5 golden items at
`temperature 0`.

`--verify N` is not decoration; it is the part that catches a wrong merge:

```
compliance on these 5 items: merged 5/5 vs adapter 4/5
merge equivalence: argmax identical at 1873/1898 positions (98.6828%)
```

The second line is the real test: the reference completions are teacher-forced through
base+adapter and through the merged checkpoint, and the per-position argmax is compared. It is
**not** 100 % and must not be — bf16 is not bit-exact, and near ties (20/963 positions in a
2-item probe had a top-2 margin under 0.05 logits) flip. The gate is 97 %; a wrong base model or
a merge done on 4-bit weights lands far below it. The first line is deliberately reported, not
gated: because those ties flip, a *correct* merge can change one golden item's verdict
(here one item went fail → ok). Greedy text from a merged model is never identical to the
adapter's, so never gate on text equality.

Two llama.cpp specifics that cost time, both handled by the script:

- the converter takes the vocabulary from `vocab.json` + `merges.txt` (GPT-2-style BPE, Qwen
  included) and only falls back to that path via a `FileNotFoundError` from `sentencepiece`, so
  both are required — `merge` copies the legacy files from the base repo and `pyproject.toml`
  pins `sentencepiece` + `gguf` for exactly this;
- for one-shot checks, do **not** use `llama-cli -p ... --jinja -no-cnv`: it echoes the rendered
  prompt into stdout. Serve it and use the API instead:
  `llama-server -m out/gguf/<name>-Q4_K_M.gguf --port 8080 -ngl 99` → `/v1/chat/completions`.

## Gotchas in this stack

- transformers 5 removed `warmup_ratio` (`train.py:52`). The `T5Tokenizer` deprecation notices from
  Qwen's tokenizer and the `gradient_checkpointing_enable()` hint from TRL are noise.
- `USE_HUB_KERNELS=0` is set in the scripts: the optional hub kernels break `bitsandbytes` loading.
- Teacher calls must send `enable_thinking: false` for reasoning-style models, or every completion
  arrives wrapped in chain-of-thought and fails the checker.

## Layout

```tree
checker.py       deterministic format validator (also the data filter) — the reusable piece
distill.py       seeds → teacher → filtered/split datasets (resumable)
train.py         QLoRA: nf4 base + LoRA(r=16, all-linear) → out/adapter
evals.py         base / adapter / regression / before-after report
export_gguf.py   merge → verify → GGUF → quantize
.env.example     teacher endpoint and run-size knobs
```

MIT licensed. Base model Qwen3-4B-Instruct-2507 and the seed corpus Salesforce/wikitext carry
their own licences — check them before publishing anything you train with this.

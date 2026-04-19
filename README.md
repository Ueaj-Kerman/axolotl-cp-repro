# Axolotl Context-Parallel Loss Inflation Repro

Minimal, standalone reproduction of a silent loss-inflation bug in
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) when combining context
parallelism with pre-packed sequences.

## The bug

When `context_parallel_size > 1` and `sample_packing: false`, Axolotl defaults
`ring_attn_func: batch_ring`. If the dataset yields sequences that pre-pack
multiple documents (using `position_ids` that reset to zero at each doc
boundary — a common convention from iclmax / NeMo-style document packing),
`BATCH_RING` rotates K/V across those internal doc boundaries without
respecting them. Queries from doc B end up attending to keys from doc A across
the shard boundary with mismatched RoPE, silently inflating the logged loss by
~1.8× (measured against a matched `cp=1` baseline on the same seed + data).
Switching to `ring_attn_func: varlen_llama3` fixes it.

## Repo layout

```
axolotl_cp_repro/
├── README.md                       (this file)
├── pyproject.toml                  (uv project, torch>=2.10+cu128, axolotl>=0.16)
├── prep_data.py                    (one-time: caches SmolLM2-135M, writes data/packed.pt)
├── repro.py                        (torchrun entry, all 3 configs)
├── config_cp1.yaml
├── config_cp2_batch_ring.yaml
├── config_cp2_varlen.yaml
└── launch.sh                       (env-vars + torchrun wrapper)
```

## Install

### Hardware / platform
- Tested on: Windows / WSL2 + RTX 5090, CUDA 12.8
- Recommended for the actual CP demo: 2× RTX 5090 (or any 2× GPU Linux box)

### Known install gotchas

- **Axolotl pins `torch==2.8.0`.** `pyproject.toml` here overrides that
  via uv's `override-dependencies` to `torch>=2.10.0`. Resolves cleanly;
  `uv sync --extra flash-attn` picks up `torch==2.11.0+cu128`.
- **Axolotl 0.16.1 also pins `transformers==5.5.0`**, but that version
  removed `is_flash_attn_greater_or_equal_2_10` which `ring-flash-attn
  0.1.8` imports unconditionally. `pyproject.toml` overrides to the
  transformers 5.3.x git rev that prime-rl ships (`rev = "5c1c72b"`). If
  this ever breaks, pin to any transformers ≤ 5.3 that still exports
  the symbol.
- `PARALLELISM_CONFIG_CP_SIZE` and `PARALLELISM_CONFIG_DP_SHARD_SIZE` must
  be exported **before** the first `Accelerator()` construction. `launch.sh`
  handles this.
- On Windows/WSL with CUDA 12.8, flash-attn needs a prebuilt wheel — the
  `flash-attn` extra here uses the same mjun0812 wheel as the parent
  project.
- SmolLM2-135M is a stock HF model, `trust_remote_code: false` is fine.
- Axolotl telemetry has a bug in 0.16.x (missing `whitelist.yaml` in the
  wheel). `launch.sh` sets `AXOLOTL_DO_NOT_TRACK=1`.

### Commands

```bash
cd /path/to/axolotl_cp_repro
uv sync --extra flash-attn
uv run python prep_data.py                        # one-time, ~30s once cached
```

## Reproducing the bug

### Local single-GPU sanity check (RTX 5090, any 1-GPU Linux box)

Confirms the baseline cp=1 loss value and that the packed data + model load cleanly:

```bash
./launch.sh 1
# or directly:
uv run python repro.py --cp 1 --max-steps 5
```

Expected output lines (format is machine-parseable):

```
[LOSS] step=0 cp=1 ring=none global_loss=<X>
[LOSS] step=1 cp=1 ring=none global_loss=<X1>
...
```

Two runs with the same config must produce identical step-0 loss to 4+
decimals (seed is pinned in all three YAMLs).

### 2×GPU CP demonstration (rented box)

On a 2× RTX 5090 / A100 / H100 machine:

```bash
uv sync --extra flash-attn
uv run python prep_data.py           # multi-doc packed (the bug case)
uv run python prep_data.py --single  # one long doc, no boundaries (control)

# Main demonstration — multi-doc packed sequences:
./launch.sh 1                     # baseline
./launch.sh 2 batch_ring          # bug:   loss inflates
./launch.sh 2 varlen_llama3       # fix:   loss matches baseline

# No-boundary control — all three must agree:
DATA_PATH=data/packed_single.pt ./launch.sh 1
DATA_PATH=data/packed_single.pt ./launch.sh 2 batch_ring
DATA_PATH=data/packed_single.pt ./launch.sh 2 varlen_llama3
```

### Measured losses

Baseline measured on a single RTX 5090 (WSL2 + CUDA 12.8, torch
2.11.0+cu128, bf16 forward). CP runs measured on 2×RTX 5090 (CUDA
12.8, torch 2.9.1+cu128, flash-attn 2.8.3, axolotl 0.16.0.dev0 / 0.16.1
branch). All runs are bitwise-deterministic across invocations.

**Multi-doc packed data** (`data/packed.pt`, pack 0 = 5 docs with
position_id resets at each boundary):

| config                                | step-0 loss | ratio to cp=1      |
|---------------------------------------|-------------|--------------------|
| `cp=1` (baseline)                     | `3.171875`  | 1.000×             |
| `cp=2, ring_attn_func=batch_ring`     | `5.843750`  | **1.843×** (bug)   |
| `cp=2, ring_attn_func=varlen_llama3`  | `3.156250`  | 0.995× (fix)       |

**Single-doc control** (`data/packed_single.pt`, one 1024-token doc,
`position_ids` 0..1023 contiguous, zero resets). Every step is
bitwise-identical across all three configs:

| config                                | loss (all steps) |
|---------------------------------------|------------------|
| `cp=1` (baseline)                     | `3.031250`       |
| `cp=2, ring_attn_func=batch_ring`     | `3.031250`       |
| `cp=2, ring_attn_func=varlen_llama3`  | `3.031250`       |

**Conclusion.** The bug is specific to the interaction of
`BATCH_RING` with pre-packed sequences that contain multiple documents.
CP itself is fine — with a single doc spanning the whole sequence,
all three configs agree bitwise. Only when internal document boundaries
exist does `BATCH_RING` rotate K/V across them and inflate loss ~1.8×.

## File-the-issue text

Copy-paste for an Axolotl GitHub issue:

> **Context-parallel + pre-packed sequences silently inflate loss with
> `ring_attn_func: batch_ring`**
>
> **Summary.** When `context_parallel_size > 1` and `sample_packing: false`,
> Axolotl selects `ring_attn_func: batch_ring` by default. If the incoming
> dataset pre-packs multiple documents per sequence with `position_ids`
> that reset at each doc boundary (the iclmax / NeMo-Automodel packed
> pretraining convention), `BATCH_RING` rotates K/V across internal doc
> boundaries during the ring pass, causing queries from one document to
> attend to keys from a different document with mismatched RoPE. Logged
> loss is inflated ~1.8× compared to a matched `cp=1` baseline on the
> same seed + data. Setting `ring_attn_func: varlen_llama3` resolves it
> because VARLEN derives `cu_seqlens` from `position_ids` and restricts
> ring rotation to within each document.
>
> **Repro.** See <link-to-this-repo>. Runs in ~1 minute on a 2-GPU box.
>
> **Expected.** Step-0 loss should match the `cp=1` baseline within
> floating-point noise regardless of CP degree.
>
> **Actual.** Step-0 loss with `batch_ring` is >= 1.3× the baseline;
> `varlen_llama3` matches baseline as expected.
>
> **Suggested fix.** Either (a) make `varlen_llama3` the default when
> `position_ids` are provided (detect resets), or (b) loud-warn / error
> when `sample_packing=false` but `position_ids` contain resets and
> `batch_ring` is selected. Today the misconfiguration silently corrupts
> the loss.

## Design notes

- **No Axolotl Trainer used.** `repro.py` is a single-file torchrun entry
  that loads SmolLM2-135M + our packed data, manually shards the sequence
  along the CP rank, and calls Axolotl's
  `axolotl.monkeypatch.ring_attn.register_ring_attn_from_device_mesh` to
  swap flash-attn-2 for ring-flash-attn — exactly as Axolotl does
  internally. This isolates the bug to the ring-attn layer without
  Accelerate/Trainer complication.
- **Model.** `HuggingFaceTB/SmolLM2-135M`, seq_len=1024 — small enough that
  a forward + backward is seconds and flash-attn JIT is cheap.
- **Data.** 8 fixed documents hardcoded in `prep_data.py`, packed into
  4-8 sequences of 1024 tokens with position_ids resetting at each doc
  boundary.
- **Determinism.** `seed: 1337` in every YAML; `set_seed` is called before
  model load. Two runs with the same args must match to 4+ decimals.

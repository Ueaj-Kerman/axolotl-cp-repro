"""Minimal context-parallel bug repro.

Reproduces the Axolotl CP loss inflation on pre-packed sequences with
`ring_attn_func: batch_ring`. Uses Axolotl's own monkeypatch module to
swap flash-attention-2 for ring-flash-attn; manually shards the
sequence along the CP dim and computes loss on the local shard.

Run:
    uv run python repro.py --cp 1 --max-steps 5
    torchrun --nproc-per-node=2 repro.py --cp 2 --ring batch_ring --max-steps 5
    torchrun --nproc-per-node=2 repro.py --cp 2 --ring varlen_llama3 --max-steps 5

Output (machine-parseable):
    [LOSS] step=0 cp=1 ring=none global_loss=3.1234
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from transformers import AutoModelForCausalLM

DATA_PATH = Path(__file__).resolve().parent / "data" / "packed.pt"
CONFIG_MAP = {
    1: "config_cp1.yaml",
    "batch_ring": "config_cp2_batch_ring.yaml",
    "varlen_llama3": "config_cp2_varlen.yaml",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device_mesh(world_size: int, cp_size: int) -> "torch.distributed.DeviceMesh":
    """DP-outer x CP-inner mesh with names ('dp', 'cp')."""
    from torch.distributed.device_mesh import init_device_mesh

    assert world_size % cp_size == 0, f"world_size {world_size} must be divisible by cp_size {cp_size}"
    dp_size = world_size // cp_size
    return init_device_mesh("cuda", (dp_size, cp_size), mesh_dim_names=("dp", "cp"))


def enable_axolotl_ring_attn(device_mesh, ring_attn_name: str) -> None:
    """Call Axolotl's monkeypatch to replace flash-attn-2 with ring-flash-attn."""
    from axolotl.monkeypatch.ring_attn import register_ring_attn_from_device_mesh
    from axolotl.utils.schemas.enums import RingAttnFunc

    func_map = {
        "batch_ring": RingAttnFunc.BATCH_RING,
        "varlen_llama3": RingAttnFunc.VARLEN_LLAMA3,
    }
    ring_func = func_map[ring_attn_name]
    register_ring_attn_from_device_mesh(
        device_mesh=device_mesh,
        context_parallel_dim="cp",
        heads_k_stride=1,
        ring_attn_func=ring_func,
    )


def shard_sequence(t: torch.Tensor, cp_rank: int, cp_size: int) -> torch.Tensor:
    """Contiguous chunk along dim=1 (sequence dim). t is (B, S, ...)."""
    S = t.shape[1]
    assert S % cp_size == 0, f"seq_len {S} must be divisible by cp_size {cp_size}"
    shard_len = S // cp_size
    start = cp_rank * shard_len
    return t[:, start : start + shard_len].contiguous()


def load_config(cp: int, ring: str | None) -> dict:
    key = 1 if cp == 1 else ring
    cfg_path = Path(__file__).resolve().parent / CONFIG_MAP[key]
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def compute_shifted_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard causal LM shifted CE loss. logits, labels are (B, S, ...) shaped."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )
    return loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cp", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--ring",
        type=str,
        default=None,
        choices=["batch_ring", "varlen_llama3", None],
        help="required when --cp > 1",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--data", type=str, default=str(DATA_PATH))
    args = parser.parse_args()

    if args.cp > 1 and args.ring is None:
        print("[error] --ring is required when --cp > 1", file=sys.stderr)
        sys.exit(2)

    cfg = load_config(args.cp, args.ring)
    seed = int(cfg["seed"])
    set_seed(seed)

    # dist init
    if args.cp > 1:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        if world_size != args.cp:
            if rank == 0:
                print(
                    f"[error] --cp={args.cp} but WORLD_SIZE={world_size}. "
                    f"Launch with `torchrun --nproc-per-node={args.cp}`.",
                    file=sys.stderr,
                )
            sys.exit(2)
        device_mesh = build_device_mesh(world_size, args.cp)
        cp_rank = device_mesh["cp"].get_local_rank()
        enable_axolotl_ring_attn(device_mesh, args.ring)
    else:
        world_size = 1
        rank = 0
        local_rank = 0
        torch.cuda.set_device(0)
        device_mesh = None
        cp_rank = 0

    is_rank0 = rank == 0

    # Data
    if is_rank0:
        print(f"[setup] loading packed data from {args.data}", flush=True)
    blob = torch.load(args.data, map_location="cpu", weights_only=False)
    input_ids = blob["input_ids"]
    position_ids = blob["position_ids"]
    labels = blob["labels"]
    if is_rank0:
        print(
            f"[setup] data: input_ids={tuple(input_ids.shape)} "
            f"seq_len={blob['seq_len']} model={blob['model']}",
            flush=True,
        )

    model_name = cfg["base_model"]
    dtype = torch.bfloat16 if cfg.get("bf16") else torch.float32

    if is_rank0:
        print(f"[setup] loading {model_name} dtype={dtype}", flush=True)

    # Deterministic model init — fixed seed applied above. from_pretrained is
    # deterministic for weights; the causal LM head and RoPE buffers are also
    # deterministic once we pin the manual_seed.
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
    )
    model.to(f"cuda:{local_rank}")
    model.train()

    optim = torch.optim.SGD(model.parameters(), lr=float(cfg["learning_rate"]))

    if is_rank0:
        print(
            f"[setup] ready. cp={args.cp} ring={args.ring} "
            f"rank={rank}/{world_size} cp_rank={cp_rank}",
            flush=True,
        )

    device = torch.device(f"cuda:{local_rank}")
    num_packs = input_ids.shape[0]

    for step in range(args.max_steps):
        # Cycle packs deterministically — same seed = same pack ordering.
        idx = step % num_packs
        full_ids = input_ids[idx : idx + 1].to(device)           # (1, S)
        full_pos = position_ids[idx : idx + 1].to(device)        # (1, S)
        full_lbl = labels[idx : idx + 1].to(device)              # (1, S)

        if args.cp > 1:
            # Ring attn expects per-rank sequence shards. update_ring_attn_params
            # wants the FULL position_ids so cu_seqlens covers all docs.
            from axolotl.monkeypatch.ring_attn import update_ring_attn_params

            update_ring_attn_params(full_pos)

            local_ids = shard_sequence(full_ids, cp_rank, args.cp)
            local_pos = shard_sequence(full_pos, cp_rank, args.cp)
            local_lbl = shard_sequence(full_lbl, cp_rank, args.cp)
        else:
            local_ids = full_ids
            local_pos = full_pos
            local_lbl = full_lbl

        out = model(
            input_ids=local_ids,
            position_ids=local_pos,
            use_cache=False,
        )
        logits = out.logits

        if args.cp > 1:
            # Token-count weighted loss across CP shards. Each shard contributes
            # (shard_len - 1) prediction positions at the shift boundary except
            # we lose exactly one position total per sequence (the last token has
            # no next-token label). For simplicity sum unshifted token loss
            # per-shard then mean-reduce across CP; this under-counts by one
            # token per sequence but is identical treatment across all 3 configs
            # so the ratio comparison is fair.
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = local_lbl[..., 1:].contiguous()
            per_token = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            tok_count = torch.tensor(
                float(shift_labels.numel()), device=device, dtype=per_token.dtype
            )
            # all-reduce sum of loss and tokens across CP group only.
            cp_group = device_mesh["cp"].get_group()
            dist.all_reduce(per_token, op=dist.ReduceOp.SUM, group=cp_group)
            dist.all_reduce(tok_count, op=dist.ReduceOp.SUM, group=cp_group)
            loss = per_token / tok_count
        else:
            loss = compute_shifted_loss(logits, local_lbl)

        if is_rank0:
            print(
                f"[LOSS] step={step} cp={args.cp} ring={args.ring or 'none'} "
                f"global_loss={loss.item():.6f}",
                flush=True,
            )

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

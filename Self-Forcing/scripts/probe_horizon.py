#!/usr/bin/env python3
"""Bisect the largest feasible global-window cache for KVQuant4Video."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Callable

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SELF_FORCING_ROOT = REPO_ROOT / "Self-Forcing" / "third_party" / "Self-Forcing"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kv_quant import efficiency_record as efficiency
from kv_quant.factory import parse_method


def bisect_horizon(
    fits: Callable[[int], bool], low: int, high: int
) -> tuple[int, list[dict]]:
    """Return the largest fitting point on the 12-frame horizon grid."""
    low = efficiency.largest_grid_horizon(int(low))
    high = efficiency.largest_grid_horizon(int(high))
    if low > high:
        return 0, []
    grid = list(range(low, high + 1, 12))
    log: list[dict] = []
    left, right = 0, len(grid) - 1
    best = -1
    while left <= right:
        middle = (left + right) // 2
        frames = grid[middle]
        fit = bool(fits(frames))
        log.append({"frames": frames, "fit": fit})
        if fit:
            best = middle
            left = middle + 1
        else:
            right = middle - 1
    return (grid[best] if best >= 0 else 0), log


def _load_generate_module():
    spec = importlib.util.spec_from_file_location(
        "kvquant_generate_for_horizon",
        Path(__file__).with_name("01_generate.py"),
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load Self-Forcing/01_generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cache_fits(
    frames: int,
    args: argparse.Namespace,
    generate,
    quantizer,
    stats_out: dict[str, int],
) -> bool:
    """Construct the pipeline and allocate the method's resident cache at ``frames``."""
    latent_frames = (int(frames) + 3) // 4
    device = torch.device("cuda")
    pipeline = None
    resident_buffers = None
    try:
        torch.cuda.reset_peak_memory_stats(device)
        pipeline = generate.initialize_pipeline(
            config_path=args.config_path,
            default_config_path=args.default_config_path,
            checkpoint_path=args.checkpoint_path,
            use_ema=True,
            device=device,
            low_memory=False,
            local_attn_size=latent_frames,
        )
        pipeline._initialize_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=device)
        if quantizer is None:
            pipeline._initialize_kv_cache(batch_size=1, dtype=torch.bfloat16, device=device)
            generate.ensure_kv_cache_capacity(
                pipeline, latent_frames, dtype=torch.bfloat16, device=device
            )
            kv_bytes = efficiency.tensor_bytes(
                [b[k] for b in pipeline.kv_cache1 for k in ("k", "v")]
            )
        else:
            generate._initialize_quantized_kv_shells(
                pipeline,
                batch_size=1,
                num_output_frames=latent_frames,
                dtype=torch.bfloat16,
                device=device,
            )
            first = pipeline.kv_cache1[0]
            active_tokens = latent_frames * int(pipeline.frame_seq_length)
            per_layer_bytes = int(
                quantizer.estimate_active_kv_bytes(
                    active_tokens,
                    first["batch_size"],
                    first["num_heads"],
                    first["head_dim"],
                )
            )
            resident_buffers = [
                torch.empty(per_layer_bytes, dtype=torch.uint8, device=device)
                for _ in pipeline.kv_cache1
            ]
            kv_bytes = per_layer_bytes * len(pipeline.kv_cache1)
        stats_out["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        stats_out["kv_resident_bytes"] = int(kv_bytes)
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        del resident_buffers
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _paper_label(method_name: str) -> tuple[str, int | None]:
    labels = {
        "BF16": ("BF16", None),
        "RTN_INT2": ("RTN", 2),
        "RTN_INT4": ("RTN", 4),
        "KIVI_INT2": ("KIVI", 2),
        "KIVI_INT4": ("KIVI", 4),
        "QUAROT_KV_INT2": ("QuaRot", 2),
        "QUAROT_KV_INT4": ("QuaRot", 4),
    }
    try:
        return labels[method_name]
    except KeyError as error:
        raise ValueError(f"unsupported horizon method: {method_name}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=SELF_FORCING_ROOT / "configs" / "self_forcing_dmd.yaml",
    )
    parser.add_argument(
        "--default-config-path",
        type=Path,
        default=SELF_FORCING_ROOT / "configs" / "default_config.yaml",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "self_forcing_dmd.pt",
    )
    parser.add_argument("--probe-frames", type=int, default=3009)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-path", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    canonical_method, quantizer = parse_method(args.method)
    method, bits = _paper_label(canonical_method)
    generate = _load_generate_module()
    best_stats: dict[str, int] = {"peak_allocated_bytes": 0, "kv_resident_bytes": 0}
    best_frames_seen = 0

    def _probe(frames: int) -> bool:
        nonlocal best_frames_seen
        probe_stats: dict[str, int] = {}
        ok = _cache_fits(frames, args, generate, quantizer, probe_stats)
        if ok and frames >= best_frames_seen:
            best_frames_seen = frames
            best_stats.update(probe_stats)
        return ok

    best, probes = bisect_horizon(_probe, low=9, high=args.probe_frames)
    latent_probe = (int(args.probe_frames) + 3) // 4
    prompt_indices = [0]
    prompt_hash = ""
    if args.prompt_path and args.prompt_path.is_file():
        prompt_hash = hashlib.sha256(args.prompt_path.read_bytes()).hexdigest()
    device = torch.device("cuda:0")
    payload = efficiency.build_horizon_payload(
        repo="kv-quant-4-videogen",
        method=method,
        bits=bits,
        run={
            "model": "Self-Forcing",
            "width": 832,
            "height": 480,
            "frames": int(args.probe_frames),
            "latent_frames": latent_probe,
            "prompts_sha256": prompt_hash,
            "prompt_indices": prompt_indices,
            "seed": int(args.seed),
            "num_gpus": 1,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_uuid": generate._efficiency_gpu_uuid(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "",
            "local_attn_size": latent_probe,
        },
        budget={
            "device_total_bytes": int(torch.cuda.get_device_properties(device).total_memory),
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "exclusive_device": True,
        },
        probe_mode="bisect_on_init",
        max_feasible_frames=best,
        oom_reached=best < int(args.probe_frames),
        peak_allocated_bytes_at_max=best_stats["peak_allocated_bytes"],
        kv_resident_bytes_at_max=best_stats["kv_resident_bytes"],
        bisect_probes=probes,
    )
    efficiency.write_record(args.output, payload)
    print(f"{canonical_method}: max feasible horizon {best} frames ({len(probes)} probes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

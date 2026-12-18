"""Benchmark real top-down training steps without saving or changing a model."""

import argparse
import csv
import gc
import os
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from sleap.gui.learning.training_worker import limit_cpu, resume_config


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ssd-cache", type=Path)
    parser.add_argument("--cpu-limit", type=int, default=3)
    parser.add_argument("--batches", nargs="+", type=int, default=[4, 8, 16, 24])
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if (
        args.samples < 1
        or args.repeats < 1
        or any(b < 1 or args.samples % b for b in args.batches)
    ):
        parser.error(
            "Use positive counts and a sample count divisible by every batch size."
        )
    if args.output.exists():
        parser.error("Choose a new CSV file.")
    return args


def measure(net, checkpoint, batches, ids, batch_size, mode, seed):
    """Warm up, restore model and optimizer, then time a fixed sample count."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    net.load_state_dict(checkpoint["state_dict"])
    opt = torch.optim.Adam(p for p in net.parameters() if p.requires_grad)
    opt.load_state_dict(deepcopy(checkpoint["optimizer_states"][0]))
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "16-mixed")
    dtype = torch.bfloat16 if mode == "bf16-mixed" else torch.float16
    updates = 0

    def count_update(*_):
        nonlocal updates
        updates += 1

    opt.register_step_post_hook(count_update)

    def step(indices):
        opt.zero_grad(set_to_none=True)
        batch = batches(indices)
        with torch.autocast(
            "cuda", dtype=dtype, enabled=mode != "32-true", cache_enabled=False
        ):
            loss = net.training_step(batch, 0)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss.detach()

    for _ in range(5):
        step(ids[:batch_size])
    warm_skips = 5 - updates
    net.load_state_dict(checkpoint["state_dict"])
    opt.load_state_dict(deepcopy(checkpoint["optimizer_states"][0]))
    updates = 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    losses = [step(ids[i : i + batch_size]) for i in range(0, len(ids), batch_size)]
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    skipped = len(losses) - updates
    finite = torch.stack(losses).isfinite().all().item()
    status = "nonfinite" if not finite else "skipped" if skipped else "ok"
    return dict(
        status=status,
        seconds=round(seconds, 4),
        samples_per_s=round(len(ids) / seconds, 2),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        last_loss=losses[-1].item(),
        warmup_skips=warm_skips,
        skipped=skipped,
    )


def main():
    args = arguments()
    limit_cpu(args.cpu_limit)
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
    import torch
    import sleap_io as sio
    from sleap_nn.data.custom_datasets import get_train_val_datasets
    from sleap_nn.training.lightning_modules import LightningModel
    from sleap.gui.learning.cuda_training import TrainingBatches, supported
    from sleap.gui.learning.frame_cache import persistent_frames

    print(torch.cuda.get_device_name(0), psutil.Process().cpu_affinity(), flush=True)
    cfg = resume_config(args.checkpoint, {})
    if cfg.trainer_config.optimizer_name != "Adam":
        raise ValueError("This benchmark supports Adam checkpoints only.")
    cfg.data_config.data_pipeline_fw = "torch_dataset_cache_img_memory"
    with persistent_frames(args.ssd_cache):
        train, val = get_train_val_datasets(
            [sio.load_slp(p) for p in cfg.data_config.train_labels_path],
            [sio.load_slp(p) for p in cfg.data_config.val_labels_path],
            cfg,
            rank=0,
        )
    if not supported(train):
        raise ValueError("This dataset is not supported by GPU preprocessing.")
    batches = TrainingBatches.prepare(train, torch.device("cuda:0"), min(args.batches))
    if batches is None:
        raise RuntimeError("Cannot prepare a fixed-size image cache.")
    size = len(train)
    del train, val
    net = LightningModel.get_lightning_model_from_config(config=cfg).cuda().train()
    # Keep the real loss and diagnostics, with no Trainer or external loggers.
    net.log = lambda *a, **kw: None
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    modes = ["32-true", "16-mixed"]
    if torch.cuda.is_bf16_supported():
        modes.append("bf16-mixed")
    fields = [
        "repeat",
        "batch",
        "precision",
        "samples",
        "cache",
        "status",
        "seconds",
        "samples_per_s",
        "peak_allocated_mib",
        "last_loss",
        "warmup_skips",
        "skipped",
    ]
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for repeat in range(1, args.repeats + 1):
            rng = np.random.default_rng(repeat)
            ids = rng.choice(size, args.samples, replace=size < args.samples).tolist()
            cases = list(product(args.batches, modes))
            rng.shuffle(cases)
            for batch, mode in cases:
                gc.collect()
                torch.cuda.empty_cache()
                cache = str(batches.images.device)
                try:
                    result = measure(net, checkpoint, batches, ids, batch, mode, repeat)
                except torch.cuda.OutOfMemoryError:
                    result = dict(status="oom")
                row = dict(
                    repeat=repeat,
                    batch=batch,
                    precision=mode,
                    samples=len(ids),
                    cache=cache,
                    **result,
                )
                writer.writerow(row)
                f.flush()
                print(row, flush=True)
                if str(batches.images.device) != cache:
                    raise RuntimeError(
                        "Cache moved to RAM. Rerun with smaller batches."
                    )


if __name__ == "__main__":
    main()

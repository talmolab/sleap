"""Run training in an isolated worker with optional CUDA preprocessing."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

import psutil
from omegaconf import OmegaConf


def limit_cpu(count):
    """Apply the limit only to this training process and its children."""
    if count <= 0:
        return
    proc = psutil.Process()
    if hasattr(proc, "cpu_affinity"):
        proc.cpu_affinity(proc.cpu_affinity()[:count])
    else:
        raise RuntimeError("CPU affinity is not supported on this platform")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(min(2, count))


def resume_config(path, output):
    """Restore the original split and architecture, never re-split on resume."""
    folder = Path(path).parent
    cfg = OmegaConf.load(folder / "training_config.yaml")
    trainer = cfg.trainer_config
    train, val = [], []
    for i in range(len(cfg.data_config.train_labels_path)):
        for split, files in (("train", train), ("val", val)):
            labels = folder / f"labels_gt.{split}.{i}.slp"
            if not labels.is_file():
                raise FileNotFoundError(f"Missing saved training split: {labels}")
            files.append(labels.as_posix())
    cfg.data_config.train_labels_path = train
    cfg.data_config.val_labels_path = val
    cfg.data_config.validation_fraction = 0.0
    cfg.data_config.cache_img_path = None
    cfg.data_config.use_existing_imgs = False
    cfg.model_config.pretrained_backbone_weights = None
    cfg.model_config.pretrained_head_weights = None
    for key in (
        "max_epochs",
        "run_name",
        "ckpt_dir",
        "zmq",
        "trainer_accelerator",
        "trainer_devices",
        "trainer_device_indices",
        "use_wandb",
        "wandb",
    ):
        if key in output:
            trainer[key] = output[key]
    trainer.resume_ckpt_path = Path(path).as_posix()
    trainer.save_ckpt = True
    trainer.model_ckpt.save_last = True
    return cfg


@contextmanager
def full_precision_validation(precision):
    """Preserve peak detection and NumPy-compatible scores under AMP."""
    if precision == "32-true":
        yield
        return
    import torch
    from sleap_nn.training.lightning_modules import (
        CentroidLightningModule,
        TopDownCenteredInstanceLightningModule,
    )

    models = (CentroidLightningModule, TopDownCenteredInstanceLightningModule)
    original = {model: model.validation_step for model in models}
    try:
        for model, step in original.items():
            model.validation_step = torch.autocast("cuda", enabled=False)(step)
        yield
    finally:
        for model, step in original.items():
            model.validation_step = step


def main():
    """Run one GUI job with optional cached CUDA batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cpu-limit", type=int, default=0)
    parser.add_argument("--cuda-cache", action="store_true")
    parser.add_argument("--ssd-cache", type=Path)
    parser.add_argument(
        "--precision", choices=("32-true", "bf16-mixed", "16-mixed"), default="32-true"
    )
    args = parser.parse_args()
    limit_cpu(args.cpu_limit)
    if args.ssd_cache:
        os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

    import torch
    from loguru import logger
    from sleap_nn.train import run_training
    from sleap_nn.training import model_trainer

    cfg = OmegaConf.load(args.config)
    trainer = cfg.trainer_config
    if args.cpu_limit:
        torch.set_num_threads(min(2, args.cpu_limit))
        logger.info(f"Training CPU affinity: {psutil.Process().cpu_affinity()}")
    if trainer.resume_ckpt_path:
        cfg = resume_config(trainer.resume_ckpt_path, trainer)
        trainer = cfg.trainer_config
        state = torch.load(
            trainer.resume_ckpt_path, weights_only=True, map_location="cpu"
        )
        epoch = state["epoch"] + 1
        if epoch >= trainer.max_epochs:
            raise ValueError(
                f"Checkpoint already completed {epoch} epochs. Increase total epochs."
            )
        logger.info(
            f"Restoring epoch {epoch}, step {state['global_step']} and saved splits"
        )
        del state

    if not args.cuda_cache:
        run_training(cfg)
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU preprocessing requires CUDA. Disable it for CPU training."
        )

    if args.precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not support BF16.")
    # sleap-nn 0.3.4 leaves the Lightning Trainer precision unset.
    os.environ["PL_TRAINER_PRECISION"] = args.precision
    logger.info(f"CUDA training precision: {args.precision}")

    from sleap.gui.learning.cuda_training import accelerated_loader
    from sleap.gui.learning.frame_cache import persistent_frames

    trainer.trainer_accelerator = "cuda"
    trainer.trainer_devices = 1
    trainer.trainer_device_indices = [0]
    trainer.train_data_loader.num_workers = 0
    trainer.val_data_loader.num_workers = 0
    trainer.save_ckpt = True
    trainer.model_ckpt.save_last = True
    cfg.data_config.data_pipeline_fw = "torch_dataset_cache_img_memory"
    # sleap-nn 0.3.4 constructs loaders inside ModelTrainer.train. Intercept
    # only this worker's factory, preserving validation, callbacks and evaluation.
    factory = model_trainer.get_train_val_dataloaders

    def loaders(*a, **kw):
        train, val = factory(*a, **kw)
        return accelerated_loader(train, torch.device("cuda:0")), val

    model_trainer.get_train_val_dataloaders = loaders
    try:
        with persistent_frames(args.ssd_cache):
            with full_precision_validation(args.precision):
                run_training(cfg)
    finally:
        model_trainer.get_train_val_dataloaders = factory


if __name__ == "__main__":
    main()

"""Incremental, lossless cache for top-down training."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import sleap_io as sio
import torch
from loguru import logger
from sleap_io.io.video_reading import MediaVideo
from sleap_nn.data.custom_datasets import (
    BaseDataset,
    CentroidDataset,
    CenteredInstanceDataset,
)


def digest(*values):
    return sha256(repr(values).encode()).hexdigest()


def video_key(video):
    """Never use transient SLP video indices or split membership as identities."""
    path = Path(video.filename).resolve(strict=True)
    stat = path.stat()
    return digest(
        str(path),
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ino,
        video.backend.plugin,
        video.grayscale,
        sio.__version__,
    )


def cached(path, build):
    """NPZ is uncompressed and CRC-checked. Publish only complete entries."""
    try:
        with np.load(path, allow_pickle=False) as entry:
            return tuple(entry[k] for k in entry.files), True
    except (FileNotFoundError, BadZipFile, EOFError, ValueError, KeyError):
        pass
    arrays = build()
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            np.savez(f, *arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return arrays, False


def fill_frames(ds, labels, root):
    """Read in source order, then restore the dataset's original shuffled keys."""
    groups = {}
    for item in ds.lf_idx_list:
        i, j = item["labels_idx"], item["lf_idx"]
        video = labels[i].videos[item["video_idx"]]
        if video.backend is None:
            video.open()
        if not isinstance(video.backend, MediaVideo):
            return False
        groups.setdefault(video, []).append((item["frame_idx"], (i, j)))
    ds.ssd_paths = {}
    start = perf_counter()

    def fill(video):
        folder = root / video_key(video)
        folder.mkdir(parents=True, exist_ok=True)
        hits = 0
        for idx, key in sorted(groups[video]):
            path = folder / f"{idx}.npz"

            def decode():
                frame = video[idx]
                if frame.shape[-1] == 1:
                    frame = frame[..., 0]
                return (np.ascontiguousarray(frame),)

            (image,), hit = cached(path, decode)
            ds.cache[key] = image
            ds.ssd_paths[key] = path
            hits += hit
        video.close()
        return hits

    hits = total = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for video, n in zip(groups, pool.map(fill, groups)):
            total += len(groups[video])
            hits += n
            logger.info(
                f"SSD frames: {total}/{len(ds.lf_idx_list)}, "
                f"hits={hits}, built={total - hits}"
            )
    logger.info(
        f"SSD frames complete: hits={hits}, built={total - hits}, "
        f"seconds={perf_counter() - start:.2f}"
    )
    return True


@contextmanager
def persistent_frames(root):
    """Scope the sleap-nn adapter to this single-device training worker."""
    if not root:
        yield
        return
    folder = Path(root).expanduser().resolve() / "frames-v1"
    original = BaseDataset._fill_cache

    def fill(ds, labels, *args, **kwargs):
        if (
            type(ds) in (CentroidDataset, CenteredInstanceDataset)
            and ds.cache_img == "memory"
            and not ds.tiling_enabled
            and not ds.use_negative_frames
            and fill_frames(ds, labels, folder)
        ):
            return
        return original(ds, labels, *args, **kwargs)

    BaseDataset._fill_cache = fill
    try:
        yield
    finally:
        BaseDataset._fill_cache = original


def prepared_sample(ds, index, build):
    """Cache only deterministic preprocessing, keyed by labels and geometry."""
    centered = type(ds) is CenteredInstanceDataset
    item = (ds.instance_idx_list if centered else ds.lf_idx_list)[index]
    raw = ds.ssd_paths[item["labels_idx"], item["lf_idx"]]
    instances = item["instances"]
    if centered:
        instances = [instances[item["inst_idx"]]]
    points = tuple(
        (tuple(inst.numpy().shape), inst.numpy().tobytes()) for inst in instances
    )
    token = digest(
        "prepared-v1",
        type(ds).__name__,
        ds.ensure_rgb,
        ds.ensure_grayscale,
        tuple(ds.max_hw),
        ds.scale,
        ds.max_stride,
        getattr(ds, "crop_size", None),
        ds.anchor_ind,
        ds.centroid_method,
        ds.centroid_fallback,
        getattr(ds, "max_instances", None),
        getattr(ds, "use_user_centroids", False),
        item.get("user_centroids"),
        points,
    )
    path = raw.with_name(f"{raw.stem}-{token}.npz")
    values, hit = cached(path, lambda: tuple(x.numpy() for x in build(ds, index)))
    return tuple(torch.from_numpy(x) for x in values), hit

"""Optional single-GPU training batches for sleap-nn 0.3.4 top-down models."""

import math

import numpy as np
import psutil
import skia
import torch
import torch.nn.functional as F
from loguru import logger

from sleap_nn.data.custom_datasets import (
    CentroidDataset,
    CenteredInstanceDataset,
    InfiniteDataLoader,
)
from sleap_nn.data.instance_centroids import generate_centroids
from sleap_nn.data.instance_cropping import generate_crops
from sleap_nn.data.normalization import convert_to_grayscale, convert_to_rgb
from sleap_nn.data.providers import filter_oob_points
from sleap_nn.data.resizing import apply_pad_to_stride, apply_resizer, apply_sizematcher
from sleap_nn.data.skia_augmentation import _transform_keypoints_tensor


def supported(ds):
    """Never silently drop a requested transform or a weighted negative sample."""
    if type(ds) not in (CentroidDataset, CenteredInstanceDataset):
        return False
    if ds.cache_img != "memory" or ds.tiling_enabled or ds.use_negative_frames:
        return False
    if not ds.apply_aug:
        return True
    for aug, allowed in (
        (ds.intensity_aug, ()),
        (ds.geometric_aug, ("rotation_p", "scale_p")),
    ):
        if aug and any(
            v for k, v in aug.items() if k.endswith("_p") and k not in allowed
        ):
            return False
    return True


def expanded_crop(ds, index):
    """Keep the extra margin until AFTER rotation, as in CenteredInstanceDataset."""
    item = ds.instance_idx_list[index]
    img = ds.cache[item["labels_idx"], item["lf_idx"]]
    if img.ndim == 2:
        img = img[..., None]
    image = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0)
    if ds.ensure_rgb:
        image = convert_to_rgb(image)
    elif ds.ensure_grayscale:
        image = convert_to_grayscale(image)
    image, scale = apply_sizematcher(image, *ds.max_hw)
    points = (
        torch.as_tensor(
            item["instances"][item["inst_idx"]].numpy(), dtype=torch.float32
        )
        * scale
    )
    center = generate_centroids(
        points[None],
        anchor_ind=ds.anchor_ind,
        method=ds.centroid_method,
        fallback=ds.centroid_fallback,
    )[0]
    side = int(ds.crop_size * math.sqrt(2))
    sample = generate_crops(image, points, center, (side, side))
    return sample["instance_image"][0], sample["instance"][0]


def fixed_sample(ds, i):
    if type(ds) is CenteredInstanceDataset:
        return expanded_crop(ds, i)
    sample = ds[i]
    points = sample["centroids"][0].clone()
    points[int(sample["num_instances"]) :] = torch.nan
    return sample["image"][0], points


def place_cache(images, device, reserve):
    """Keep the host cache when the accelerator lacks room for model and batch."""
    if (
        device.type == "cuda"
        and images.nbytes + reserve <= torch.cuda.mem_get_info(device)[0]
    ):
        try:
            return images.to(device)
        except torch.cuda.OutOfMemoryError:
            logger.warning("VRAM cache allocation failed, using system memory.")
        torch.cuda.empty_cache()
    return images


class TrainingBatches:
    """Collate sampled indices without changing the model, optimizer or validation."""

    def __init__(self, ds, images, points, device):
        self.images, self.points, self.device = images, points, device
        self.crop = getattr(ds, "crop_size", None)
        if self.crop:
            self.frames = torch.tensor(
                [row["frame_idx"] for row in ds.instance_idx_list], dtype=torch.int32
            )
        self.stride = ds.confmap_head_config.output_stride
        self.sigma = ds.confmap_head_config.sigma * self.stride
        self.scale = ds.scale
        self.max_stride = ds.max_stride
        self.aug = dict(ds.geometric_aug) if ds.apply_aug and ds.geometric_aug else {}

    @classmethod
    def prepare(cls, ds, device, batch_size):
        # Run the stock deterministic operations once. Hold a single contiguous
        # buffer, not a list of full images or dense heatmaps.
        augment = ds.apply_aug
        ds.apply_aug = False
        hits = 0

        def sample(i):
            nonlocal hits
            if not hasattr(ds, "ssd_paths"):
                return fixed_sample(ds, i)
            from sleap.gui.learning.frame_cache import prepared_sample

            values, hit = prepared_sample(ds, i, fixed_sample)
            hits += hit
            return values

        try:
            image, points = sample(0)
            size = image.nbytes * len(ds)
            if (
                image.dtype != torch.uint8
                or size > psutil.virtual_memory().available * 0.75
            ):
                return None
            cache = image.new_empty((len(ds), *image.shape))
            coords = points.new_empty((len(ds), *points.shape))
            cache[0], coords[0] = image, points
            for i in range(1, len(ds)):
                img, pts = sample(i)
                if img.shape != image.shape or pts.shape != points.shape:
                    return None
                cache[i], coords[i] = img, pts
                if i % 500 == 0:
                    logger.info(f"Preparing GPU training images: {i}/{len(ds)}")
        finally:
            ds.apply_aug = augment
        # Estimate activation headroom conservatively for full-resolution U-Nets.
        reserve = max(
            6 * 1024**3, batch_size * image.shape[-1] * image.shape[-2] * 1400
        )
        if hasattr(ds, "ssd_paths"):
            logger.info(f"SSD prepared: hits={hits}, built={len(ds) - hits}")
        cache = place_cache(cache, device, reserve)
        logger.info(
            f"GPU preprocessing enabled: {len(ds)} images, "
            f"{size / 2**30:.2f} GiB on {cache.device}"
        )
        return cls(ds, cache, coords, device)

    def _warp(self, images, ids):
        """Use an inverse grid in Skia pixel-center coordinates."""
        h, w = images.shape[-2:]
        aug = self.aug
        matrices, points = [], []
        for i in ids:
            m = skia.Matrix()
            if aug.get("rotation_p") and np.random.random() < aug["rotation_p"]:
                m.setRotate(
                    np.random.uniform(aug["rotation_min"], aug["rotation_max"]),
                    w / 2,
                    h / 2,
                )
            if aug.get("scale_p") and np.random.random() < aug["scale_p"]:
                s = np.random.uniform(aug["scale_min"], aug["scale_max"])
                m.preScale(s, s, w / 2, h / 2)
            points.append(_transform_keypoints_tensor(self.points[i], m))
            inv = skia.Matrix()
            if not m.invert(inv):
                raise ValueError("Non-invertible training transform")
            a, b, _, c, d, *_ = inv.get9()
            matrices.append([[a, b * h / w, 0.0], [c * w / h, d, 0.0]])
        theta = torch.tensor(matrices, device=self.device, dtype=torch.float32)
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        images = F.grid_sample(images.float(), grid, align_corners=False).round_()
        return images, torch.stack(points).to(self.device)

    def __call__(self, ids):
        try:
            return self._batch(ids)
        except torch.cuda.OutOfMemoryError:
            if not self.images.is_cuda:
                raise
            logger.warning("Insufficient VRAM for preprocessing. Moving cache to RAM.")
        self.images = self.images.cpu()
        torch.cuda.empty_cache()
        return self._batch(ids)

    def _batch(self, ids):
        images = self.images[ids].to(self.device)
        if self.aug.get("rotation_p") or self.aug.get("scale_p"):
            images, points = self._warp(images, ids)
        else:
            points = self.points[ids].to(self.device)
        if self.crop:
            # Skia maps an input span of crop_size - 1 to crop_size output pixels.
            size = self.crop
            margin = (images.shape[-1] - size) / 2
            ratio = (size - 1) / images.shape[-1]
            theta = torch.eye(2, 3, device=self.device).mul_(ratio)
            # The crop is centered at (expanded_size - 1) / 2 in Skia.
            theta[:, 2] = -1 / images.shape[-1]
            theta = theta.expand(len(ids), -1, -1)
            grid = F.affine_grid(
                theta, (*images.shape[:2], size, size), align_corners=False
            )
            images = (
                F.grid_sample(images.float(), grid, align_corners=False).round_().byte()
            )
            images, points = apply_resizer(images, points - margin, self.scale)
            images = apply_pad_to_stride(images, self.max_stride)
            points = filter_oob_points(points, *images.shape[-2:])
        h, w = images.shape[-2:]
        x = torch.arange(0, w, self.stride, device=self.device)
        y = torch.arange(0, h, self.stride, device=self.device)
        dx = x[None, None, None, :] - points[:, :, 0, None, None]
        dy = y[None, None, :, None] - points[:, :, 1, None, None]
        maps = torch.exp(
            -(dx.square() + dy.square()) / (2 * self.sigma**2)
        ).nan_to_num_()
        if self.crop:
            return {
                "instance_image": images[:, None],
                "instance": points[:, None],
                "confidence_maps": maps[:, None],
                "frame_idx": self.frames[ids],
            }
        return {
            "image": images.byte()[:, None],
            "centroids": points[:, None],
            "centroids_confidence_maps": maps.amax(1, keepdim=True)[:, None],
        }


def accelerated_loader(train, device):
    """Retain the stock loader for unsupported datasets and configurations."""
    ds = train.dataset
    if train.num_workers or not supported(ds):
        logger.warning(
            "Unsupported loader or augmentation. Keeping SLEAP preprocessing."
        )
        return train
    batches = TrainingBatches.prepare(ds, device, train.batch_size)
    if batches is None:
        logger.warning(
            "Fixed-size image cache unavailable. Keeping SLEAP preprocessing."
        )
        return train
    return InfiniteDataLoader(
        dataset=range(len(ds)),
        batch_size=train.batch_size,
        len_dataloader=len(train),
        sampler=train.sampler,
        collate_fn=batches,
        pin_memory=False,
        num_workers=0,
    )

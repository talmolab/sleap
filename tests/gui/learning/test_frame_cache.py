"""Persistent caching should never substitute labels, order or transforms."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("sleap_nn")
torch = pytest.importorskip("torch")
fc = pytest.importorskip("sleap.gui.learning.frame_cache")


def test_atomic_and_bad_cache(tmp_path):
    path = tmp_path / "image.npz"
    raw = np.arange(400, dtype=np.uint8)
    (a,), hit = fc.cached(path, lambda: (raw,))
    assert not hit and np.array_equal(a, raw)
    (b,), hit = fc.cached(path, lambda: pytest.fail("unexpected decode"))
    assert hit and np.array_equal(a, b)
    path.write_bytes(path.read_bytes()[:80])
    (c,), hit = fc.cached(path, lambda: (raw,))
    assert not hit and np.array_equal(a, c)


def test_frame_identity_and_addition(tmp_path, monkeypatch):
    class Media:
        def __init__(self):
            self.filename = tmp_path / "sample.mp4"
            self.filename.write_bytes(b"v1")
            self.backend = self
            self.plugin = "opencv"
            self.grayscale = False
            self.reads = []

        def __getitem__(self, frame):
            self.reads.append(frame)
            return np.full((8, 8, 3), frame, dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(fc, "MediaVideo", Media)
    video = Media()

    def fill(ids):
        ds = SimpleNamespace(
            cache={},
            lf_idx_list=[
                dict(lf_idx=i, video_idx=0, labels_idx=0, frame_idx=f)
                for i, f in enumerate(ids)
            ],
        )
        assert fc.fill_frames(ds, [SimpleNamespace(videos=[video])], tmp_path)
        for i, f in enumerate(ids):
            assert (ds.cache[0, i] == f).all()

    fill([12, 4])
    assert video.reads == [4, 12]
    fill([4, 15, 12])
    assert video.reads == [4, 12, 15]
    fill([15])
    assert video.reads == [4, 12, 15]
    video.filename.write_bytes(b"new video")
    fill([12])
    assert video.reads == [4, 12, 15, 12]


@pytest.mark.parametrize("kind", [fc.CentroidDataset, fc.CenteredInstanceDataset])
def test_edit_invalidates_only_affected_sample(kind, tmp_path):
    ds = object.__new__(kind)
    ds.ssd_paths = {(0, i): tmp_path / f"{i}.npz" for i in range(2)}
    ds.ensure_rgb, ds.ensure_grayscale = True, False
    ds.max_hw, ds.scale, ds.max_stride = (8, 8), 1.0, 8
    ds.anchor_ind, ds.centroid_method, ds.centroid_fallback = 0, None, None
    ds.lf_idx_list = ds.instance_idx_list = [
        dict(labels_idx=0, lf_idx=i, inst_idx=0, instances=[torch.tensor([[1.0, 1.0]])])
        for i in range(2)
    ]
    builder = Mock(return_value=(torch.zeros(1, dtype=torch.uint8), torch.ones(2)))

    def hits():
        return [fc.prepared_sample(ds, i, builder)[1] for i in range(2)]

    assert hits() == [False, False]
    assert hits() == [True, True]
    ds.lf_idx_list[0]["instances"][0][0, 1] = 3.0
    assert hits() == [False, True]
    ds.scale = 0.5
    assert hits() == [False, False]
    assert builder.call_count == 5


def test_unsupported_media_skips_both_cache_layers(tmp_path):
    ds = SimpleNamespace(
        cache={}, lf_idx_list=[dict(labels_idx=0, video_idx=0, lf_idx=0, frame_idx=8)]
    )
    labels = [SimpleNamespace(videos=[SimpleNamespace(backend=object())])]
    assert not fc.fill_frames(ds, labels, tmp_path)
    assert not hasattr(ds, "ssd_paths")
    assert not list(tmp_path.iterdir())


def test_benchmark_keeps_equal_sample_counts(tmp_path):
    from sleap.gui.learning.training_benchmark import arguments

    output = tmp_path / "results.csv"
    args = ["--checkpoint", "last.ckpt", "--output", str(output)]
    defaults = arguments(args)
    assert defaults.cpu_limit == 3 and defaults.repeats == 3
    assert all(defaults.samples % n == 0 for n in defaults.batches)
    with pytest.raises(SystemExit):
        arguments(args + ["--samples", "13"])
    output.write_text("saved results")
    with pytest.raises(SystemExit):
        arguments(args)
    assert output.read_text() == "saved results"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast")
@pytest.mark.parametrize("precision", ["bf16-mixed", "16-mixed"])
def test_amp_uses_full_precision_only_during_validation(monkeypatch, precision):
    from sleap.gui.learning.training_worker import full_precision_validation
    from sleap_nn.training.lightning_modules import (
        CentroidLightningModule,
        TopDownCenteredInstanceLightningModule,
    )

    classes = (CentroidLightningModule, TopDownCenteredInstanceLightningModule)

    def probe(self):
        return torch.is_autocast_enabled("cuda")

    for cls in classes:
        monkeypatch.setattr(cls, "validation_step", probe)
    with torch.autocast("cuda", dtype=torch.float16):
        with full_precision_validation(precision):
            assert torch.is_autocast_enabled("cuda")
            assert all(not cls.validation_step(None) for cls in classes)
        assert all(cls.validation_step is probe for cls in classes)
        assert torch.is_autocast_enabled("cuda")

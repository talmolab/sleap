"""Tests for the optional top-down training path. No CUDA hardware required."""

from types import SimpleNamespace
from unittest.mock import Mock

from omegaconf import OmegaConf
import pytest

from sleap.gui.learning import runners
from sleap.gui.learning.dialog import TrainingEditorWidget
from sleap.gui.learning.main_tab import MainTabWidget
from sleap.gui.learning.training_worker import limit_cpu, resume_config


def test_training_fields(qtbot):
    widget = MainTabWidget(mode="training")
    qtbot.addWidget(widget)
    fields = widget._fields
    assert not fields["gui.ssd_cache"].isEnabled()
    assert not fields["gui.precision"].isEnabled()
    assert not fields["gui.cuda_cache"].isChecked()
    assert fields["gui.ssd_cache"].text() == ""
    if "gui.cpu_limit" in fields:
        assert fields["gui.cpu_limit"].value() == 0
    fields["gui.ssd_cache"].setText("frames")
    fields["trainer_config.trainer_devices"].setValue(4)
    fields["gui.cuda_cache"].click()
    data = widget.get_form_data()
    assert data["gui.cuda_cache"]
    assert data["gui.ssd_cache"] == "frames"
    assert data["gui.precision"] == "32-true"
    assert fields["gui.precision"].isEnabled()
    assert fields["gui.ssd_cache"].isEnabled()
    assert data["trainer_config.trainer_accelerator"] == "cuda"
    assert data["trainer_config.trainer_devices"] == 1
    assert not data["_trainer_devices_auto"]
    assert data["trainer_config.train_data_loader.num_workers"] == 0
    assert (
        data["trainer_config.save_ckpt"] and data["trainer_config.model_ckpt.save_last"]
    )
    assert not fields["trainer_config.trainer_devices"].isEnabled()
    fields["gui.cuda_cache"].click()
    assert fields["trainer_config.trainer_devices"].isEnabled()


def test_cpu_limit_honors_existing_affinity(monkeypatch):
    process = Mock()
    process.cpu_affinity.return_value = [1, 3, 5, 7]
    monkeypatch.setattr(
        "sleap.gui.learning.training_worker.psutil.Process", lambda: process
    )
    monkeypatch.setattr("sleap.gui.learning.training_worker.os.environ", {})
    limit_cpu(0)
    process.cpu_affinity.assert_not_called()
    limit_cpu(2)
    process.cpu_affinity.assert_called_with([1, 3])


def test_resume_uses_saved_split_and_new_output(tmp_path):
    cfg = OmegaConf.create(
        {
            "data_config": {"train_labels_path": ["project.slp"]},
            "model_config": {"pretrained_head_weights": "old.ckpt"},
            "trainer_config": {"model_ckpt": {}, "max_epochs": 5, "run_name": "old"},
        }
    )
    info = SimpleNamespace(path=str(tmp_path / "training_config.yaml"))
    OmegaConf.save(cfg, info.path)
    best, last = tmp_path / "best.ckpt", tmp_path / "last.ckpt"
    best.touch()
    assert TrainingEditorWidget._saved_checkpoint(info) is None
    split = [tmp_path / f"labels_gt.{name}.0.slp" for name in ("train", "val")]
    for f in split:
        f.touch()
    assert TrainingEditorWidget._saved_checkpoint(info) == best.as_posix()
    last.touch()
    assert TrainingEditorWidget._saved_checkpoint(info) == last.as_posix()
    output = {"run_name": "new", "max_epochs": 8}
    job = resume_config(last, output)
    assert job.trainer_config.resume_ckpt_path == last.as_posix()
    assert job.trainer_config.model_ckpt.save_last
    assert job.trainer_config.run_name == "new"
    assert job.trainer_config.max_epochs == 8
    assert job.model_config.pretrained_head_weights is None
    assert job.data_config.train_labels_path == [split[0].as_posix()]
    assert job.data_config.val_labels_path == [split[1].as_posix()]
    assert OmegaConf.load(info.path) == cfg


def test_cancel_keeps_checkpoints_and_stops_pipeline(tmp_path, monkeypatch):
    job = OmegaConf.create(
        {
            "trainer_config": {
                "run_name": "old",
                "ckpt_dir": tmp_path.as_posix(),
                "save_ckpt": True,
            }
        }
    )
    labels = SimpleNamespace(videos=[], user_labeled_frames=[])
    heads = [
        SimpleNamespace(dont_retrain=False, head_name=h, config=job)
        for h in ("centroid", "centered_instance")
    ]
    (tmp_path / "old.centroid.n=0").mkdir()
    saved = tmp_path / "old.centroid.n=0.1"

    def cancel(job_config, **kwargs):
        assert job_config.trainer_config.run_name == saved.name
        saved.mkdir()
        (saved / "last.ckpt").touch()
        return str(saved), "canceled"

    monkeypatch.setattr(runners, "train_subprocess", cancel)
    paths = runners.run_gui_training("sample.slp", labels, heads, {}, gui=False)
    assert paths == {"centroid": None}
    assert (saved / "last.ckpt").is_file()


def test_cache_falls_back_before_and_during_allocation(monkeypatch):
    pytest.importorskip("sleap_nn")
    from sleap.gui.learning.cuda_training import place_cache, torch

    images = Mock(nbytes=50)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 200))
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    device = torch.device("cuda:0")
    assert place_cache(images, device, 55) is images
    images.to.assert_not_called()
    images.to.side_effect = torch.cuda.OutOfMemoryError()
    assert place_cache(images, device, 45) is images
    torch.cuda.empty_cache.assert_called_once()


def test_preprocessing_oom_evicts_cache_and_retries_once(monkeypatch):
    pytest.importorskip("sleap_nn")
    from sleap.gui.learning.cuda_training import TrainingBatches, torch

    batch = TrainingBatches.__new__(TrainingBatches)
    batch.images = Mock(is_cuda=True)
    host = batch.images.cpu.return_value
    batch._batch = Mock(side_effect=[torch.cuda.OutOfMemoryError(), "recovered"])
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    assert batch([1]) == "recovered"
    assert batch.images is host
    assert batch._batch.call_count == 2


def test_centered_re_crop_matches_skia():
    pytest.importorskip("sleap_nn")
    from sleap.gui.learning.cuda_training import TrainingBatches, torch
    from sleap_nn.data.instance_cropping import make_centered_bboxes, crop_and_resize

    ds = SimpleNamespace(
        crop_size=32,
        instance_idx_list=[{"frame_idx": 42}],
        confmap_head_config=SimpleNamespace(output_stride=2, sigma=2.5),
        scale=1.0,
        max_stride=8,
        apply_aug=False,
    )
    image = torch.arange(45 * 45, dtype=torch.uint8).reshape(1, 1, 45, 45)
    points = torch.tensor([[[22.0, 22.0], [0.0, 0.0]]])
    batch = TrainingBatches(ds, image, points, torch.device("cpu"))([0])
    boxes = make_centered_bboxes(points[0, 0], 32, 32)[None]
    expected = crop_and_resize(image, boxes, (32, 32))
    diff = (batch["instance_image"][0].float() - expected.float()).abs()
    assert diff.mean() < 0.2
    assert (batch["instance"][0, 0, 0] == 15.5).all()
    assert batch["confidence_maps"][0, 0, 1].count_nonzero() == 0
    assert batch["frame_idx"].item() == 42

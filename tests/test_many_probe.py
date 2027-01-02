import json

import numpy as np
import torch

from anyzoom import finetune as ft
from anyzoom import many_probe as mp
from anyzoom import three_inputs as ti
from anyzoom.config import load_config


def scan(folder, subject, qc):
    import nibabel as nib
    for part in ("image", "seg", "qc"):
        (folder / "synthseg" / part).mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(0).integers(1, 100, (90, 100, 110)).astype(np.float32)
    seg = np.zeros(x.shape, np.int32)
    seg[10:50, 10:60, 10:60], seg[50:80, 10:60, 10:60] = 2, 42
    for part, a in (("image", x), ("seg", seg)):
        nib.save(nib.Nifti1Image(a, np.eye(4)), folder / "synthseg" / part / f"{subject}.nii.gz")
    (folder / "synthseg" / "qc" / f"{subject}.csv").write_text(f"subject,a,b\n{subject},{qc},0.9\n")


def test_regions_by_the_views_of_the_label_test(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYZOOM_ROOT", str(tmp_path / "root"))
    scan(tmp_path, "s1", 0.8)
    scan(tmp_path, "s2", 0.5)
    (tmp_path / "subjects.txt").write_text("s1\ns2\n")
    kept, lowest = mp.kept_subjects(tmp_path)
    assert kept == ["s1"] and lowest == {"s1": 0.8, "s2": 0.5}
    volume = mp.ArrayVolume(tmp_path, "s1")
    assert volume.x.shape == (110, 100, 90)  # z, y, x
    _, counts = ti.extract(volume, ft.Plan(unit="acquisition"), load_config(["configs/pilot.yaml"]), {}, torch.device("cpu"))
    total = counts.sum(0)
    assert total[0] == 40 * 50 * 50 and total[1] == 30 * 50 * 50 and total[2:].sum() == 0


def test_classes_need_tokens_in_every_group():
    a, b = torch.zeros(300, 3), torch.zeros(300, 3)
    a[:150, 0], a[150:, 1] = 1, 1
    b[:250, 0], b[250:, 2] = 1, 1
    assert mp.chosen_classes({"g1": ({}, a), "g2": ({}, b)}) == [0]
    assert json.dumps(list(mp.REGIONS))

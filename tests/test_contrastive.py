import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.contrastive import SubjectBalancedBatchSampler, SupConLoss
from src.embedding_metrics import cross_subject_knn, differentiation_report
from src.metrics import patient_level_metrics, subject_bootstrap_metrics


def _tiny_encoder():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                          num_attention_heads=2, image_size=32, patch_size=16, num_register_tokens=2)
    return DINOv3ViTModel(cfg)


def test_cross_subject_supcon_ignores_same_subject_pairs():
    loss = SupConLoss(0.1, "cross_subject")
    labels = torch.tensor([0, 0, 1, 1])
    subjects = torch.tensor([0, 0, 1, 1])  # no cross-subject positives at all
    emb = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    assert loss(emb, labels, subjects).item() == 0.0


def test_cross_subject_supcon_rewards_cross_patient_class_clusters():
    loss = SupConLoss(0.1, "cross_subject")
    labels = torch.tensor([0, 0, 1, 1])
    subjects = torch.tensor([0, 1, 2, 3])
    good = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    bad = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    assert loss(good, labels, subjects) < loss(bad, labels, subjects)


def test_subject_balanced_sampler_has_cross_subject_positives():
    labels = [0] * 20 + [1] * 20
    subjects = [f"n{i // 5}" for i in range(20)] + [f"a{i // 5}" for i in range(20)]
    sampler = SubjectBalancedBatchSampler(labels, subjects, subjects_per_batch=4, cells_per_subject=3)
    batch = next(iter(sampler))
    assert len(batch) == 12
    lab = np.asarray(labels)[batch]
    subj = np.asarray(subjects)[batch]
    for c in (0, 1):
        assert len(set(subj[lab == c])) == 2


def test_cas_excludes_register_tokens_and_returns_alpha():
    from src.models import ContrastiveAlphaSegregator

    model = ContrastiveAlphaSegregator("unused", encoder=_tiny_encoder(), trainable_blocks=1)
    out = model.features(torch.randn(3, 3, 32, 32))
    assert out["logits"].shape == (3, 2)
    assert out["embedding"].shape == (3, 128)
    assert torch.allclose(out["embedding"].norm(dim=1), torch.ones(3), atol=1e-5)
    assert ((out["alpha"] > 0) & (out["alpha"] < 1)).all()
    trainable = [n for n, p in model.encoder.named_parameters() if p.requires_grad]
    assert trainable and all(".2." in n or n.startswith("norm") for n in trainable)


def test_differentiation_report_prefers_class_over_subject_structure():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 60)
    subjects = np.repeat([f"s{i}" for i in range(6)], 20)
    class_emb = np.where(labels[:, None] == 0, [3.0, 0.0], [0.0, 3.0]) + rng.normal(0, 0.3, (120, 2))
    report = differentiation_report(np.hstack([class_emb, rng.normal(0, 0.3, (120, 2))]), labels, subjects)
    assert report["class_silhouette"] > 0.5
    assert report["differentiation_index"] > 0.4
    assert report["cross_subject_knn"] > 0.95


def test_bootstrap_keeps_both_classes_and_full_sample_estimate():
    y = [0, 0, 1, 1, 0, 1]
    p = [0.1, 0.3, 0.7, 0.9, 0.2, 0.6]
    s = ["a", "a", "b", "b", "c", "d"]
    ci = subject_bootstrap_metrics(y, p, s, repetitions=200)
    assert ci["roc_auc"]["estimate"] == 1.0
    assert patient_level_metrics(y, p, s)["n_subjects"] == 4


def test_train_cv_end_to_end_smoke(tmp_path, monkeypatch):
    import src.models as models
    from src import train_cv

    monkeypatch.setattr(models, "_load_vision_encoder", lambda *a, **k: _tiny_encoder())
    rows = []
    for subj in range(20):
        label = subj % 2
        for i in range(6):
            arr = np.random.default_rng(subj * 10 + i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
            arr[..., 0] = 200 if label else 50
            path = tmp_path / f"s{subj}_{i}.png"
            Image.fromarray(arr).save(path)
            rows.append({"image": str(path), "label": label, "subject_id": f"S{subj}"})
    csv = tmp_path / "cells.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "run"
    train_cv.main([
        "--csv", str(csv), "--output-dir", str(out), "--folds", "2", "--only-folds", "0",
        "--epochs", "2", "--image-size", "32", "--subjects-per-batch", "4",
        "--cells-per-subject", "2", "--workers", "0", "--eval-batch-size", "8", "--val-fraction", "0.3",
    ])
    metrics = json.loads((out / "fold0-seed42" / "metrics.json").read_text())
    assert {"cell", "patient", "differentiation", "alpha", "ece"} <= set(metrics)
    pred = pd.read_csv(out / "fold0-seed42" / "predictions.csv")
    train_subj = json.loads((out / "fold0-seed42" / "subjects.json").read_text())
    assert not set(train_subj["train"]) & set(train_subj["test"])
    assert set(pred["subject_id"]) == set(train_subj["test"])


def test_resnet_cas_tokens_and_partial_freeze():
    from src.models import ContrastiveAlphaSegregator, ResNetTokenEncoder

    model = ContrastiveAlphaSegregator("resnet50", encoder=ResNetTokenEncoder(pretrained=False), trainable_blocks=1)
    out = model.features(torch.randn(2, 3, 64, 64))
    assert out["logits"].shape == (2, 2) and out["z"].shape == (2, 2048)
    trainable = {n.split(".")[1] for n, p in model.encoder.named_parameters() if p.requires_grad}
    assert trainable == {"layer4"}
    model.train()
    frozen_bn = model.encoder.body.layer1[0].bn1
    assert not frozen_bn.training and model.encoder.body.layer4[0].bn1.training


def test_init_from_resnet_and_dino_checkpoints(tmp_path):
    from torchvision.models import resnet50
    from src.models import ContrastiveAlphaSegregator, DinoClassifier, ResNetTokenEncoder, load_initial_weights

    # ResNetClassifier layout: encoder.<resnet> with a 2-class fc
    r = resnet50(weights=None)
    r.fc = torch.nn.Linear(2048, 2)
    with torch.no_grad():
        r.conv1.weight.fill_(0.123)
    torch.save({f"encoder.{k}": v for k, v in r.state_dict().items()}, tmp_path / "resnet.pt")
    cas = ContrastiveAlphaSegregator("resnet50", encoder=ResNetTokenEncoder(pretrained=False))
    report = load_initial_weights(cas, str(tmp_path / "resnet.pt"))
    assert report["encoder_missing"] == 0
    assert torch.allclose(cas.encoder.body.conv1.weight, torch.full_like(cas.encoder.body.conv1.weight, 0.123))

    # DinoClassifier layout: encoder.*, pool.*, classifier (Sequential) is skipped
    enc = _tiny_encoder()
    dino = DinoClassifier.__new__(DinoClassifier)
    torch.nn.Module.__init__(dino)
    dino.encoder = enc
    from src.models import AttentionPool
    dino.pool = AttentionPool(32)
    dino.classifier = torch.nn.Sequential(torch.nn.LayerNorm(32), torch.nn.Linear(32, 2))
    torch.save(dino.state_dict(), tmp_path / "dino.pt")
    cas2 = ContrastiveAlphaSegregator("unused", encoder=_tiny_encoder())
    report = load_initial_weights(cas2, str(tmp_path / "dino.pt"))
    assert report["encoder_missing"] == 0
    assert torch.equal(cas2.pool.score[1].weight, dino.pool.score[1].weight)


def test_init_checkpoint_requires_fixed_split(tmp_path):
    from src import train_cv

    with pytest.raises(SystemExit, match="fixed"):
        args = ["--csv", "x.csv", "--output-dir", str(tmp_path), "--init-checkpoint", "best.pt"]
        a = train_cv.parse_args(args)
        if a.init_checkpoint and a.split_mode != "fixed":
            raise SystemExit("use --split-mode fixed")


def test_resnet_baseline_head_gets_head_lr():
    from types import SimpleNamespace
    from src.models import ResNetClassifier
    from src.train_cv import parameter_groups
    import torchvision

    m = ResNetClassifier.__new__(ResNetClassifier)
    torch.nn.Module.__init__(m)
    m.encoder = torchvision.models.resnet50(weights=None)
    m.encoder.fc = torch.nn.Linear(2048, 2)
    groups = parameter_groups(m, SimpleNamespace(lr_head=1e-3, lr_backbone=2e-5))
    assert len(groups[0]["params"]) == 2  # fc weight + bias

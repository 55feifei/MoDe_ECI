from pathlib import Path

import numpy as np
import pytest
import torch

from mode_eci import training
from mode_eci.evaluation import align_predictions, decode_existence, evaluate, metrics, prf, validation_metrics
from mode_eci.gate import gate_loss, masked_weights, teacher_targets
from mode_eci.io import claim_run, load_config


@pytest.mark.parametrize("name", ["bert_mlm", "roberta_mlm", "bart_slots", "bart_slots_dall_split3407_existence"])
def test_default_gate_in_shipped_configs(name):
    gate = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml")["gate"]
    assert (gate["name"], gate["revision"]) == (
        "FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    )


def test_teacher_values_mask_and_all_wrong():
    probabilities = torch.tensor([[[.10, .80, .10], [.15, .70, .15], [.55, .35, .10], [.40, .25, .35]],
                                  [[.50, .40, .10], [.10, .40, .50], [0., 0., 0.], [0., 0., 0.]]])
    labels = torch.tensor([1, 1])
    mask = torch.tensor([[True] * 4, [True, True, False, False]])
    targets, covered = teacher_targets(probabilities, labels, mask, 1.0)
    assert np.allclose(targets[0], [.524979, .475021, 0, 0], atol=1e-6)
    assert covered.tolist() == [True, False]
    assert targets[1].sum() == 0
    logits = torch.zeros(2, 4, requires_grad=True)
    settings = {"temperature": 1., "teacher_temperature": 1., "teacher_weight": .5, "objective": "G3"}
    loss = gate_loss(logits, probabilities, labels, mask, settings)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[1, 2:] == 0)
    # 全错专家也能经融合得到正确标签，故覆盖率不是融合理论上界。
    assert probabilities[1, :2].mean(0).argmax() == 1


@pytest.mark.parametrize("objective", ["G1", "G2", "G3"])
@pytest.mark.parametrize("focal_alpha,existence_focal_weight", [
    (None, 0.0), ([0.25, 0.75, 0.75], 0.0), ([0.25, 0.75, 0.75], 0.5),
])
def test_gate_losses_are_finite(objective, focal_alpha, existence_focal_weight):
    logits = torch.tensor([[1., 0., 3.]], requires_grad=True)
    q = torch.tensor([[[.7, .2, .1], [.1, .8, .1], [0., 0., 0.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    loss = gate_loss(logits, q, torch.tensor([1]), mask,
                     {"objective": objective, "temperature": 1., "teacher_temperature": .1, "teacher_weight": .5,
                      "focal_alpha": focal_alpha, "existence_focal_weight": existence_focal_weight})
    active_weights = logits[0, :2].softmax(0)
    gold_prob = active_weights @ q[0, :2, 1]
    alpha = 1. if focal_alpha is None else focal_alpha[1]
    existence_prob = active_weights @ q[0, :2, 1:].sum(-1)
    focal = -alpha * (1 - gold_prob).square() * gold_prob.log()
    focal = focal - existence_focal_weight * alpha * (1 - existence_prob).square() * existence_prob.log()
    teacher = -active_weights[1].log()
    torch.testing.assert_close(loss, {"G1": focal, "G2": teacher, "G3": focal + 0.5 * teacher}[objective])
    loss.backward()
    assert q.grad is None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2] == 0
    weights = masked_weights(logits, mask, top_k=1)
    assert weights.tolist() == [[1., 0., 0.]]


def test_wrong_direction_counts_fp_and_fn_and_coverage_is_strict():
    value = prf([1, 0], [2, 0], directional=True)
    assert (value["tp"], value["fp"], value["fn"]) == (0, 1, 1)
    assert prf([1], [2])["f1"] == 1
    assert prf([0], [0], True)["f1"] is None
    with pytest.raises(ValueError, match="missing"):
        align_predictions([{"pair_id": "q"}], [])


def test_threshold_metrics_and_validation_use_the_same_labels():
    labels = [1, 1, 1, 0]
    probabilities = [[.45, .33, .22], [.49, .20, .31], [.51, .24, .25], [.50, .25, .25]]
    assert decode_existence(probabilities, 0.5).tolist() == [1, 2, 0, 1]
    report = metrics(labels, probabilities, existence_threshold=0.5)
    assert report["existence"]["f1"] == report["direction"]["f1"] == 0.0
    decoded = report["threshold_decoding"]
    assert decoded["existence"]["f1"] == pytest.approx(2 / 3)
    assert decoded["direction"]["f1"] == pytest.approx(1 / 3)
    assert decoded["mean_f1"] == pytest.approx(0.5)

    validation = validation_metrics(labels, probabilities, existence_threshold=0.5)
    assert validation == {"selection_f1": decoded["mean_f1"], "existence_f1": decoded["existence"]["f1"],
                          "direction_f1": decoded["direction"]["f1"], "existence_threshold": 0.5, "nll": report["nll"]}
    assert metrics([0], probabilities[-1:], existence_threshold=0.5)["threshold_decoding"]["mean_f1"] is None
    assert validation_metrics([0], probabilities[-1:], existence_threshold=0.5)["selection_f1"] == 0.0


def test_training_breaks_joint_selection_ties_by_direction_then_nll(assets, tmp_path, monkeypatch):
    settings = dict(assets[0]["training"], epochs=4, patience=2)
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(training, "collate", lambda rows, tokenizer: {"input": torch.ones(len(rows), 1)})
    validation = iter([
        {"selection_f1": 0.5, "direction_f1": 0.2, "nll": 0.1},
        {"selection_f1": 0.5, "direction_f1": 0.4, "nll": 1.0},
        {"selection_f1": 0.5, "direction_f1": 0.4, "nll": 0.8},
        {"selection_f1": 0.49, "direction_f1": 0.49, "nll": 0.1},
    ])
    saved = []
    summary = training.fit(model, [{}], None, settings, 3407, tmp_path,
                           lambda current, batch, examples: current(batch["input"]).square().mean(),
                           lambda current: next(validation), lambda current: saved.append(current.bias.detach().clone()))
    assert summary["best_epoch"] == 3 and len(saved) == 3


def test_direction_f1_by_sentence_distance_and_reversal_policy():
    pairs, predictions = [], []
    samples = [(1, 1, 0), (1, 2, 0), (0, 2, 0), (0, 0, 0),
               (2, 2, 2), (1, 1, 1), (2, 1, 1), (1, 0, 1)]
    for i, (gold, predicted, distance) in enumerate(samples):
        pairs.append({"pair_id": str(i), "label": gold})
        probabilities = np.eye(3)[predicted].tolist()
        expert = {"probabilities": probabilities, "coverage": {"truncated": False}, "retrieval": None}
        predictions.append({"pair_id": str(i), "label": predicted, "probabilities": probabilities,
                            "features": {"sentence_distance": distance, "distance_bucket": distance,
                                         "demo_cell": "D4" if distance else "D2"},
                            "experts": {"S": expert}, "branches": ["S"], "weights": [1.0],
                            "status": "success", "test_only": True})

    report = evaluate(pairs, predictions)
    assert [report[group]["direction"]["f1"] for group in ("overall", "intra", "cross")] == [0.5, 0.4, 4 / 7]
    for group, expected in {"overall": (3, 3, 1, 0.6), "intra": (1, 2, 0, 0.5),
                            "cross": (2, 1, 1, 2 / 3)}.items():
        alternative = report[group]["direction_fp_only"]
        assert tuple(alternative[key] for key in ("tp", "fp", "fn", "f1")) == expected
    assert report["label_NONE"]["direction_fp_only"]["f1"] is None

    intra_only = evaluate(pairs[:4], predictions[:4])
    assert intra_only["cross"]["n"] == 0
    assert intra_only["cross"]["direction_fp_only"]["f1"] is None


def test_experiment_config_reuse_is_rejected(tmp_path):
    claim_run(tmp_path, {"config": "a"})
    claim_run(tmp_path, {"config": "a"})
    with pytest.raises(ValueError, match="identity"):
        claim_run(tmp_path, {"config": "b"})

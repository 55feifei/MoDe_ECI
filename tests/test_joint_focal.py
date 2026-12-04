from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest
import torch
import yaml

from mode_eci.io import load_config, validate_config
from mode_eci.losses import focal_loss, relation_focal_loss


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/roberta_mlm_r2_evidence_direction_joint_focal.yaml"
DCS_CONFIG = ROOT / "configs/roberta_mlm_r2_evidence_direction_joint_focal_dcs_threshold.yaml"


@pytest.fixture
def joint_config():
    return load_config(CONFIG)


def test_joint_focal_scores_both_directions_as_causal():
    labels = torch.tensor([0, 1, 2])
    direction_prob = torch.tensor([0.45, 0.33, 0.22], dtype=torch.float64)
    existence_prob = torch.tensor([0.45, 0.55, 0.55], dtype=torch.float64)
    alpha = torch.tensor([0.25, 0.75, 0.75], dtype=torch.float64)
    log_probs = direction_prob.log().expand(3, -1)
    direction = -alpha * (1 - direction_prob).square() * direction_prob.log()
    existence = -alpha * (1 - existence_prob).square() * existence_prob.log()

    assert torch.equal(relation_focal_loss(log_probs, labels, alpha, 0.0), focal_loss(log_probs, labels, alpha))
    for index in range(3):
        sample = slice(index, index + 1)
        loss = relation_focal_loss(log_probs[sample], labels[sample], alpha[sample], 0.5)
        torch.testing.assert_close(loss, direction[index] + 0.5 * existence[index])
    torch.testing.assert_close(relation_focal_loss(log_probs, labels, alpha, 0.25), (direction + 0.25 * existence).mean())


@pytest.mark.parametrize("label", [0, 1, 2])
def test_joint_focal_gradients_at_extreme_logits(label):
    logits = torch.tensor([[1000., 0., 0.], [0., 1000., 1000.]], requires_grad=True)
    targets = torch.full((2,), label)
    alpha = torch.full((2,), 0.25 if label == 0 else 0.75)
    loss = relation_focal_loss(logits.log_softmax(-1), targets, alpha, 0.5)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


@pytest.mark.parametrize("section", ["model", "gate"])
@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf"), True, "0.5", None])
def test_joint_focal_rejects_invalid_weights(joint_config, section, weight):
    joint_config[section]["existence_focal_weight"] = weight
    with pytest.raises(ValueError, match=rf"{section}\.existence_focal_weight"):
        validate_config(joint_config)


@pytest.mark.parametrize("section", ["model", "gate"])
def test_joint_focal_requires_equal_causal_class_weights(joint_config, section):
    joint_config[section]["focal_alpha"] = [0.25, 0.75, 0.6]
    with pytest.raises(ValueError, match="both causal directions"):
        validate_config(joint_config)
    joint_config[section]["existence_focal_weight"] = 0
    validate_config(joint_config)


@pytest.mark.parametrize("section", ["model", "gate"])
def test_joint_focal_requires_direction_task(joint_config, section):
    joint_config["task"] = "existence"
    for name in ("model", "gate"):
        joint_config[name].update(focal_alpha=[0.25, 0.75], existence_focal_weight=0.0)
    validate_config(joint_config)
    joint_config[section]["existence_focal_weight"] = 0.5
    with pytest.raises(ValueError, match="requires task: direction"):
        validate_config(joint_config)


def test_joint_focal_bart_slots_requires_positive_relation_weight(joint_config):
    joint_config["model"].update(head="bart_slots", slot_relation_weight=0.0)
    with pytest.raises(ValueError, match="slot_relation_weight"):
        validate_config(joint_config)
    joint_config["model"]["slot_relation_weight"] = 1.0
    validate_config(joint_config)


def test_generate_joint_focal_config(joint_config, tmp_path):
    output = tmp_path / "joint_focal.yaml"
    args = ["create_config.py", "--base", str(CONFIG), "--output", str(output), "--existence-focal-weight", "0.25"]
    with patch.object(sys, "argv", args):
        runpy.run_path(str(ROOT / "scripts/create_config.py"), run_name="__main__")
    generated = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert generated["task"] == "direction"
    assert generated["experiment_id"] != joint_config["experiment_id"]
    for section in ("model", "gate"):
        assert joint_config[section]["existence_focal_weight"] == 0.5
        assert generated[section]["existence_focal_weight"] == 0.25
        assert generated[section]["focal_alpha"] == joint_config[section]["focal_alpha"] == [0.25, 0.75, 0.75]


def test_dcs_config_enables_threshold_selection(joint_config):
    config = load_config(DCS_CONFIG)
    assert config["branches"] == ["D1", "D2", "D3", "D4", "C", "S"]
    assert config["experiment_id"] != joint_config["experiment_id"]
    assert config["existence_threshold"] == 0.5
    assert config["model"] == joint_config["model"]


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True, "0.5"])
def test_existence_threshold_rejects_invalid_configuration(joint_config, threshold):
    joint_config["existence_threshold"] = threshold
    with pytest.raises(ValueError, match="existence_threshold"):
        validate_config(joint_config)

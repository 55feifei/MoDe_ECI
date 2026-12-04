"""专家和门控共用的 Focal Loss。"""

import torch


def focal_loss(log_probabilities, targets, target_weights=None):
    """最后一维为类别，按可广播的目标权重计算 Focal Loss 后取均值。"""
    log_pt = log_probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # expm1 在 p_t 接近 1 时也能准确计算 p_t - 1。
    loss = -log_pt * log_pt.expm1().square()
    if target_weights is not None:
        loss = loss * target_weights
    return loss.mean()


def relation_focal_loss(log_probabilities, targets, target_weights=None, existence_focal_weight=0.0):
    """可为方向分类附加无因果与两个因果方向合并后的 Focal Loss。"""
    loss = focal_loss(log_probabilities, targets, target_weights)
    if not existence_focal_weight:
        return loss
    if log_probabilities.shape[-1] != 3:
        raise ValueError("Existence focal loss requires three direction classes")
    causal_log_prob = log_probabilities[..., 1:].logsumexp(-1).clamp_max(0.0)
    existence_log_probs = torch.stack((log_probabilities[..., 0], causal_log_prob), dim=-1)
    return loss + existence_focal_weight * focal_loss(existence_log_probs, targets.ne(0).long(), target_weights)

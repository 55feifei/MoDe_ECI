"""专家和门控共用的 Focal Loss。"""


def focal_loss(log_probabilities, targets, target_weights=None):
    """最后一维为类别，按可广播的目标权重计算 Focal Loss 后取均值。"""
    log_pt = log_probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # expm1 在 p_t 接近 1 时也能准确计算 p_t - 1。
    loss = -log_pt * log_pt.expm1().square()
    if target_weights is not None:
        loss = loss * target_weights
    return loss.mean()

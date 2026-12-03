"""Награда, baseline и градиент политики REINFORCE."""

import numpy as np
from scipy.stats import rankdata
import torch


def reinforce_loss(log_prob, entropy, scores, candidates, reward_mode, entropy_weight):
    # Строка соответствует задаче, столбец — одному сэмплированному графу.
    objectives = np.asarray([score["J"] for score in scores]).reshape(-1, candidates)
    if reward_mode == "rank":
        valid = np.asarray([score["valid"] for score in scores]).reshape(objectives.shape)
        ranks = rankdata(np.where(valid, objectives, np.inf), axis=1)
        utilities = 1 - 2 * (ranks - 1) / (candidates - 1)
    elif reward_mode == "raw":
        utilities = -objectives
    else:
        raise ValueError("reward_mode должен быть raw или rank")

    rewards = torch.as_tensor(utilities, device=log_prob.device, dtype=log_prob.dtype)
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (candidates - 1)
    advantage = (rewards - baseline).flatten()
    loss = -(advantage * log_prob).mean() - entropy_weight * entropy.mean()

    valid_scores = [score for score in scores if score["valid"]]
    values = [score["J"] for score in valid_scores]
    metrics = dict(
        J=float(np.mean(values)) if values else None,
        J_median=float(np.median(values)) if values else None,
        valid=len(valid_scores),
        count=len(scores),
        zero_graphs=sum(score["zero_prediction"] for score in valid_scores),
        tasks_with_signal=int(np.count_nonzero(np.ptp(utilities, axis=1))),
        policy_loss=float(loss.detach()),
    )
    return loss, metrics

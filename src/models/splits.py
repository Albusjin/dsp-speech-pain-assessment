"""严格按受试者分组的交叉验证划分器（杜绝同人语音泄露）。"""

from collections import defaultdict
import random
from typing import Sequence


def _assert_no_subject_leakage(
    pids: Sequence[str],
    train_idx: list[int],
    val_idx: list[int],
) -> None:
    """内部硬校验：确保训练集与验证集的受试者 ID 交集严格为空。"""
    train_pids = {pids[i] for i in train_idx}
    val_pids = {pids[i] for i in val_idx}
    overlap = train_pids & val_pids
    if overlap:
        raise AssertionError(f"检测到受试者数据泄露，重叠 pid：{sorted(overlap)}")


def subject_group_kfold(
    pids: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """按受试者 pid 做分组 K 折划分，返回 (train_indices, val_indices) 列表。"""
    if n_splits < 2:
        raise ValueError(f"n_splits 必须至少为 2：{n_splits}")

    pid_list = [str(p) for p in pids]
    pid_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(pid_list):
        pid_to_indices[pid].append(idx)

    unique_pids = sorted(pid_to_indices.keys())
    if len(unique_pids) < n_splits:
        raise ValueError(
            f"受试者人数 ({len(unique_pids)}) 少于折数 n_splits ({n_splits})。"
        )

    rng = random.Random(seed)
    rng.shuffle(unique_pids)

    # 按样本数由大到小贪心均衡分配各折的受试者，使每折样本量尽量接近
    sorted_by_count = sorted(
        unique_pids,
        key=lambda p: len(pid_to_indices[p]),
        reverse=True,
    )
    fold_pids: list[list[str]] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    for pid in sorted_by_count:
        target_fold = min(range(n_splits), key=lambda f: fold_sizes[f])
        fold_pids[target_fold].append(pid)
        fold_sizes[target_fold] += len(pid_to_indices[pid])

    all_indices = list(range(len(pid_list)))
    splits: list[tuple[list[int], list[int]]] = []
    for val_pid_group in fold_pids:
        val_set = set()
        val_idx: list[int] = []
        for pid in val_pid_group:
            for i in pid_to_indices[pid]:
                val_set.add(i)
                val_idx.append(i)
        val_idx.sort()
        train_idx = [i for i in all_indices if i not in val_set]
        _assert_no_subject_leakage(pid_list, train_idx, val_idx)
        splits.append((train_idx, val_idx))

    return splits


def leave_one_subject_out(pids: Sequence[str]) -> list[tuple[list[int], list[int]]]:
    """留一受试者交叉验证（LOSO）：每次留出 1 名受试者作为验证集。"""
    pid_list = [str(p) for p in pids]
    pid_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(pid_list):
        pid_to_indices[pid].append(idx)

    unique_pids = sorted(pid_to_indices.keys())
    if len(unique_pids) < 2:
        raise ValueError("留一受试者交叉验证至少需要 2 名不同受试者。")

    all_indices = list(range(len(pid_list)))
    splits: list[tuple[list[int], list[int]]] = []
    for val_pid in unique_pids:
        val_idx = sorted(pid_to_indices[val_pid])
        val_set = set(val_idx)
        train_idx = [i for i in all_indices if i not in val_set]
        _assert_no_subject_leakage(pid_list, train_idx, val_idx)
        splits.append((train_idx, val_idx))

    return splits

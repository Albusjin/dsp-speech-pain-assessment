"""Nested subject splits and round-trip audit of persisted assignments."""

import hashlib

import pandas as pd

from src.models.cohort import PCM_KEYS, check_sources
from src.models.splits import leave_one_subject_out, subject_group_kfold

FOLD_COLUMNS = ["pid", "outer_fold", "inner_fold"]


def supports(rows, labels):
    return {int(label): rows.loc[rows.target.eq(label), "pid"].nunique() for label in labels}


def choose(rows, labels, n, seed, strict):
    if rows.pid.nunique() < n:
        return None
    support = supports(rows, labels)
    if any(count < (n if strict else 2) for count in support.values()):
        return None
    for offset in range(128):
        pairs = subject_group_kfold(rows.pid, n, seed + offset)
        if all(
            all(supports(rows.iloc[train], labels).values())
            and (not strict or all(supports(rows.iloc[val], labels).values()))
            for train, val in pairs
        ):
            return [set(rows.iloc[val].pid) for _, val in pairs]
    return None


def make_folds(rows, dev, labels, seed, loso=False):
    if len(dev) != 5 or len(set(dev)) != 5:
        raise ValueError("exactly five explicit, distinct DSP-development PIDs are required")
    evaluation = rows.loc[~rows.pid.isin(dev)].reset_index(drop=True)
    check_sources(rows)
    outer = None
    inner_sets = None
    if loso:
        outer = [set(evaluation.iloc[val].pid) for _, val in leave_one_subject_out(evaluation.pid)]
    else:
        for n in (5, 4, 3):
            candidate = choose(evaluation, labels, n, seed, strict=True)
            if candidate is None:
                continue
            inner_sets = inner_assignments(evaluation, candidate, labels, seed)
            if inner_sets is not None:
                outer = candidate
                break
    if outer is None:
        raise ValueError(f"cannot form nested 5/4/3 folds; PID support {supports(evaluation, labels)}")
    if inner_sets is None:
        inner_sets = inner_assignments(evaluation, outer, labels, seed)
    if inner_sets is None:
        raise ValueError("cannot form three inner folds with training class support")
    records = []
    for fold, (test, inners) in enumerate(zip(outer, inner_sets, strict=True)):
        records.extend((pid, fold, i) for i, pids in enumerate(inners) for pid in pids)
        records.extend((pid, fold, -1) for pid in test)
    table = pd.DataFrame(records, columns=FOLD_COLUMNS).sort_values(FOLD_COLUMNS).reset_index(drop=True)
    audit_folds(evaluation, table, labels, loso)
    return evaluation, table


def inner_assignments(evaluation, outer, labels, seed):
    assignments = []
    for fold, test in enumerate(outer):
        train = evaluation.loc[~evaluation.pid.isin(test)]
        inner_seed = seed + 1000 * (fold + 1)
        inner = choose(train, labels, 3, inner_seed, strict=True)
        if inner is None:
            inner = choose(train, labels, 3, inner_seed, strict=False)
        if inner is None:
            return None
        assignments.append(inner)
    return assignments


def membership(table, fold):
    part = table.loc[table.outer_fold.eq(fold)]
    return part.set_index("pid").inner_fold


def audit_folds(rows, table, labels, loso=False):
    expected = set(rows.pid)
    if table.duplicated(["pid", "outer_fold"]).any():
        raise ValueError("duplicate PID within an outer fold")
    outer_ids = sorted(table.outer_fold.unique())
    valid_count = len(outer_ids) == len(expected) if loso else len(outer_ids) in (3, 4, 5)
    if not valid_count or outer_ids != list(range(len(outer_ids))):
        raise ValueError("invalid outer fold IDs or count")
    tests = table.loc[table.inner_fold.eq(-1), "pid"]
    if set(tests) != expected or tests.duplicated().any():
        raise ValueError("each evaluation PID must be tested once")
    check_sources(rows)
    records = []
    for fold in outer_ids:
        mapping = membership(table, fold)
        if set(mapping.index) != expected or set(mapping) != {-1, 0, 1, 2}:
            raise ValueError("fold membership does not cover the evaluation PIDs and all inner folds")
        if loso and mapping.eq(-1).sum() != 1:
            raise ValueError("a LOSO fold must test exactly one PID")
        role = rows.pid.map(mapping)
        outer_train, outer_test = rows.loc[role.ge(0)], rows.loc[role.eq(-1)]
        for inner in (-1, 0, 1, 2):
            train = outer_train if inner == -1 else rows.loc[role.ge(0) & role.ne(inner)]
            test = outer_test if inner == -1 else rows.loc[role.eq(inner)]
            overlaps = {key: len(set(train[key]) & set(test[key])) for key in ["pid", *PCM_KEYS]}
            if any(overlaps.values()):
                raise ValueError(f"fold {fold}/{inner}: leakage {overlaps}")
            train_support = supports(train, labels)
            test_support = supports(test, labels)
            if not all(train_support.values()) or (inner == -1 and not loso and not all(test_support.values())):
                raise ValueError(f"fold {fold}/{inner}: insufficient class support")
            records.append({"outer_fold": fold, "inner_fold": inner, "train_pids": train.pid.nunique(),
                            "test_pids": test.pid.nunique(), **{f"{k}_overlap": v for k, v in overlaps.items()},
                            **{f"train_class_{k}_pids": v for k, v in train_support.items()},
                            **{f"test_class_{k}_pids": v for k, v in test_support.items()}})
    return pd.DataFrame(records)


def fold_version(table):
    ordered = table.sort_values(FOLD_COLUMNS)[FOLD_COLUMNS]
    return hashlib.sha256(ordered.to_csv(index=False, lineterminator="\n").encode()).hexdigest()

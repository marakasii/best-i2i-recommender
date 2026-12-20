"""Диагностика истории до T. Матрицы соседей здесь ещё не строятся."""

import numpy as np
import pandas as pd

from .data import CUTOFF, GROUP_COLS, HOUR_US, TIME_COL, read_history

MINUTE = HOUR_US // 60
EVENTS = ["view", "favorite", "first_text_message"]
WINDOWS = [5, 15, 30, 60, 180, 360, 1440]


def read_events(cutoff=CUTOFF):
    # Один байт на тип действия вместо строк на всём логе.
    frames = []
    for code, name in enumerate(EVENTS):
        frame = read_history(["user_id", "item_id", TIME_COL], name, end=cutoff)
        frame["kind"] = np.uint8(code)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def session_lengths(gaps, new_group, minutes):
    starts = np.flatnonzero(new_group | (gaps > minutes * MINUTE))
    return np.diff(np.append(starts, len(gaps)))


def scan_history(events, catalog, tracked_ids, buckets=32):
    """Каждый покупатель попадает в одну порцию. Счётчики складываются без дублей."""
    index = pd.Index(catalog["item_id"])
    if not index.is_unique:
        raise ValueError("Для объявления нужна одна группа каталога")
    groups = catalog.groupby(GROUP_COLS, sort=False).ngroup().to_numpy(dtype=np.int32)
    tracked = index.isin(tracked_ids)
    buyers = np.zeros(len(index), dtype=np.int32)
    viewers = np.zeros_like(buyers)
    gaps_hist = np.zeros(len(WINDOWS) + 2, dtype=np.int64)
    sessions = {w: [] for w in [15, 30, 60, 180]}
    transitions = np.zeros((len(EVENTS), len(EVENTS)), dtype=np.int64)
    selected = []
    bucket = events["user_id"] % buckets
    bins = np.array([0, *WINDOWS]) * MINUTE
    for b in range(buckets):
        batch = events.loc[bucket == b]
        # Позиция в каталоге однозначно задаёт объявление и его группу.
        pos = index.get_indexer(batch["item_id"])
        valid = pos >= 0
        pos = pos[valid].astype(np.int32)
        if not len(pos):
            continue
        user = batch["user_id"].to_numpy()[valid]
        kind = batch["kind"].to_numpy()[valid]
        time = batch[TIME_COL].to_numpy()[valid]
        group = groups[pos]
        # Основной порядок — покупатель, группа, время. Равные времена не задают направление.
        order = np.lexsort((kind, pos, time, group, user))
        user, group, time, pos, kind = (x[order] for x in (user, group, time, pos, kind))
        new_group = np.r_[True, (user[1:] != user[:-1]) | (group[1:] != group[:-1])]
        gaps = np.diff(time, prepend=time[0])
        gaps_hist += np.bincount(np.searchsorted(bins, gaps[~new_group]), minlength=len(gaps_hist))
        for w, parts in sessions.items():
            parts.append(np.bincount(session_lengths(gaps, new_group, w)))

        # Для соседних переходов пропускаются смена группы, одинаковый ID и ничьи по времени.
        mask = (~new_group[1:] & (pos[1:] != pos[:-1]) &
                (gaps[1:] > 0) & (gaps[1:] <= 30 * MINUTE))
        np.add.at(transitions, (kind[:-1][mask], kind[1:][mask]), 1)

        pairs = pd.DataFrame({"user_id": user, "pos": pos})
        for dest, frame in [(buyers, pairs), (viewers, pairs.loc[kind == 0])]:
            counts = frame.drop_duplicates()["pos"].value_counts(sort=False)
            dest[counts.index] += counts.to_numpy(dtype=np.int32)

        # Для проверки достижимости целей достаточно событий по якорям и целям.
        keep = tracked[pos]
        selected.append(pd.DataFrame({
            "buyer": user[keep], "item_id": index.values[pos[keep]],
            "time": time[keep], "kind": kind[keep],
        }))

    for w, parts in sessions.items():
        total = np.zeros(max(map(len, parts)), dtype=np.int64)
        for part in parts:
            total[:len(part)] += part
        sessions[w] = total
    audience = pd.DataFrame({"buyers": buyers, "viewers": viewers}, index=index)
    jumps = pd.DataFrame(transitions, index=EVENTS, columns=EVENTS)
    return audience, gaps_hist, sessions, jumps, pd.concat(selected, ignore_index=True)


def pair_distances(checks, tracked, buckets=16):
    """Минимальный разрыв по каждому типу пары. Обе стороны принадлежат одному покупателю."""
    keys = ["buyer", "target"]
    checks = checks.astype({"target": tracked["item_id"].dtype})
    names = ["view ↔ view", "view → view", "view → favorite", "view → message"]
    parts = []
    bucket = tracked["buyer"] % buckets
    for b in range(buckets):
        events = tracked.loc[bucket == b].rename(columns={"item_id": "target"})
        # Для каждого просмотра A достаточно найти ближайшее подходящее событие по B.
        views = events.loc[events["kind"] == 0, ["buyer", "target", "time"]]
        left = views.rename(columns={"target": "anchor"}).merge(
            checks.reset_index(names="row"), on="anchor"
        )
        left = left.merge(events[keys].drop_duplicates(), on=keys).sort_values("time")
        if left.empty:
            continue
        minima = []
        for name, kind in zip(names, [0, 0, 1, 2]):
            symmetric = name == names[0]
            right = events.loc[events["kind"] == kind, keys + ["time"]]
            right = right.rename(columns={"time": "end"}).sort_values("end")
            matched = pd.merge_asof(
                left, right, by=keys, left_on="time", right_on="end",
                direction="nearest" if symmetric else "forward", allow_exact_matches=symmetric,
            )
            delta = (matched["end"] - matched["time"]).abs()
            other = matched["buyer"] != matched["user_id"]
            minima.append(pd.DataFrame({name: delta, name + " · другие": delta.where(other)}))
        frame = pd.concat(minima, axis=1)
        frame["row"] = matched["row"]
        parts.append(frame.groupby("row").min())
    if not parts:
        return pd.DataFrame(index=checks.index, columns=[s + suffix for s in names
                            for suffix in ("", " · другие")], dtype=float)
    return pd.concat(parts).groupby(level=0).min().reindex(checks.index)

"""Target-free symbolic context features built from the surface vowel sequence."""
from __future__ import annotations

import pandas as pd


def _identity(frame: pd.DataFrame, which: int) -> tuple[str, str]:
    if frame.empty:
        return ("NONE", "NONE")
    row = frame.iloc[which]
    return (str(row.vowel_symbol_native), str(int(row.atr_label)))


def build_symbolic_context_features(vowels: pd.DataFrame):
    """Context-vowel identities, ATR values and counts for every target, never reading the target itself."""
    rows = []
    max_context = int(vowels.groupby("word_token_id").size().max() - 1)
    by_word = {w: g.sort_values("vowel_position") for w, g in vowels.groupby("word_token_id", sort=False)}
    for target in vowels.itertuples(index=False):
        g = by_word[target.word_token_id]
        left = g[g.vowel_position < target.vowel_position]
        right = g[g.vowel_position > target.vowel_position]
        nearest_left, nearest_left_atr = _identity(left, -1)
        nearest_right, nearest_right_atr = _identity(right, 0)
        rightmost, rightmost_atr = _identity(right, -1)
        row = {
            "nearest_left_identity": nearest_left, "nearest_left_atr": nearest_left_atr,
            "nearest_right_identity": nearest_right, "nearest_right_atr": nearest_right_atr,
            "rightmost_context_identity": rightmost, "rightmost_context_atr": rightmost_atr,
            "n_left": len(left), "n_right": len(right), "n_non_target": len(g) - 1,
            "target_position_index": int(target.vowel_position),
            "context_blocker_present": int((pd.concat([left, right]).vowel_symbol_native == "ɑ").any()),
            "high_plus_atr_in_right": int(right.vowel_symbol_native.isin(["i", "u"]).any()),
            "distance_nearest_right": 1 if len(right) else -1,
            "distance_rightmost_context": int(right.vowel_position.max() - target.vowel_position) if len(right) else -1,
        }
        for k in range(1, max_context + 1):
            left_k = left[left.vowel_position == target.vowel_position - k]
            right_k = right[right.vowel_position == target.vowel_position + k]
            row[f"context_rel_-{k}_identity"], row[f"context_rel_-{k}_atr"] = _identity(left_k, 0)
            row[f"context_rel_+{k}_identity"], row[f"context_rel_+{k}_atr"] = _identity(right_k, 0)
        rows.append(row)
    frame = pd.DataFrame(rows, index=vowels.index)
    categorical = [c for c in frame if c.endswith("_identity") or c.endswith("_atr")]
    continuous = [c for c in frame if c not in categorical]
    return frame, categorical, continuous

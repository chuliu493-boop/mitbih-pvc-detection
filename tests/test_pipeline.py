import numpy as np

from src.mitbih_pipeline import match_peaks, split_records


def test_matching_is_one_to_one_and_respects_tolerance():
    detected = np.array([100, 102, 250, 500])
    annotated = np.array([101, 248, 600])
    assert match_peaks(detected, annotated, 3) == [(0, 0), (2, 1)]


def test_shared_subject_stays_in_one_split():
    records = [str(x) for x in range(100, 125)] + ["201", "202"]
    splits = split_records(records)
    assert {r for ids in splits.values() for r in ids} == set(records)
    assert sum("201" in ids and "202" in ids for ids in splits.values()) == 1
    assert all(len(ids) > 0 for ids in splits.values())

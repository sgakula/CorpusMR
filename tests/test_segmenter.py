from vcmr.ingestion.segmenter import VideoSegmenter

norm = VideoSegmenter.normalize_scenes


def test_long_scene_is_split_into_equal_parts():
    assert norm([(0.0, 70.0)], min_sec=0, max_sec=30) == [(0.0, 70 / 3), (70 / 3, 140 / 3), (140 / 3, 70.0)]


def test_exact_multiple_is_not_over_split():
    assert norm([(0.0, 60.0)], min_sec=0, max_sec=30) == [(0.0, 30.0), (30.0, 60.0)]


def test_short_cuts_merge_forward_and_trailing_short_merges_back():
    out = norm([(0, 1), (1, 2), (2, 10), (10, 11)], min_sec=4, max_sec=30)
    assert out == [(0, 10), (10, 11)] or out == [(0, 11)]
    assert out[-1][1] == 11 and all(b - a >= 4 for a, b in out)


def test_no_change_when_disabled():
    scenes = [(0.0, 3.0), (3.0, 8.0)]
    assert norm(scenes, min_sec=0, max_sec=0) == scenes

from shot_analyzer.baseline import detection_rate


def test_detection_rate_counts_frames_not_boxes():
    frames = [{0, 32}, {0}, set(), {32}]
    assert detection_rate(frames, 32) == 0.5
    assert detection_rate(frames, 0) == 0.5


def test_detection_rate_empty_video():
    assert detection_rate([], 32) == 0.0

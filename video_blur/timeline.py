"""Amostragem e intervalos de frames."""


def normalize_frame_windows(frame_windows, total_frames=None):
    if frame_windows is None:
        return None

    if total_frames is not None:
        total_frames = int(total_frames)

        if total_frames <= 0:
            return []

        max_frame = total_frames - 1

    else:
        max_frame = None

    normalized = []

    for window in frame_windows:
        if window is None:
            continue

        if isinstance(window, dict):
            start = window.get(
                "start_frame",
                window.get("start", None)
            )
            end = window.get(
                "end_frame",
                window.get("end", start)
            )

        else:
            try:
                start, end = window[:2]
            except (TypeError, ValueError):
                continue

        if start is None:
            continue

        if end is None:
            end = max_frame if max_frame is not None else start

        start = int(round(start))
        end = int(round(end))

        if end < start:
            start, end = end, start

        start = max(0, start)
        end = max(0, end)

        if max_frame is not None:
            start = min(start, max_frame)
            end = min(end, max_frame)

        if end < start:
            continue

        normalized.append((start, end))

    if len(normalized) == 0:
        return []

    normalized.sort()
    merged = [
        normalized[0]
    ]

    for start, end in normalized[1:]:
        last_start, last_end = merged[-1]

        if start <= last_end + 1:
            merged[-1] = (
                last_start,
                max(last_end, end)
            )

        else:
            merged.append((start, end))

    return merged


def unique_sample_frames(total_frames, sample_count):
    if total_frames <= 1:
        return [0]

    sample_count = max(1, min(sample_count, total_frames))

    if sample_count == 1:
        return [0]

    frames = [
        int(round(index * (total_frames - 1) / (sample_count - 1)))
        for index in range(sample_count)
    ]

    return sorted(set(frames))


def seconds_to_frame(seconds, fps, total_frames):
    if fps <= 0:
        return 0

    max_frame = max(0, total_frames - 1)

    return min(
        max_frame,
        max(0, int(round(seconds * fps)))
    )


def clamp_seconds(seconds, duration):
    return min(
        max(0.0, seconds),
        max(0.0, duration)
    )


def format_seconds(seconds):
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60

    return f"{minutes:02d}:{remainder:05.2f}"


def build_identity_active_windows(
    selected_people,
    sample_frame_numbers,
    total_frames
):
    if len(selected_people) == 0 or len(sample_frame_numbers) == 0:
        return None

    sample_frames = [
        int(frame_number)
        for frame_number in sample_frame_numbers
    ]
    last_sample_index = len(sample_frames) - 1
    windows = []

    for person in selected_people:
        for sample_index in person.occurrence_sample_indexes or []:
            try:
                sample_index = int(sample_index)
            except (TypeError, ValueError):
                continue

            if sample_index < 0 or sample_index > last_sample_index:
                continue

            start_index = max(0, sample_index - 1)
            end_index = min(last_sample_index, sample_index + 1)

            windows.append(
                (
                    sample_frames[start_index],
                    sample_frames[end_index]
                )
            )

    if len(windows) == 0:
        return None

    return normalize_frame_windows(
        windows,
        total_frames
    )


def build_manual_active_windows(manual_targets, total_frames):
    if len(manual_targets) == 0:
        return []

    windows = []
    max_frame = max(0, int(total_frames) - 1)

    for target in manual_targets:
        start = target.get("frame", 0)
        end = target.get("end_frame")

        if end is None:
            end = max_frame

        windows.append((start, end))

    return normalize_frame_windows(
        windows,
        total_frames
    )


def build_ranges(total_frames, fps, chunk_seconds, overlap_seconds):
    chunk_frames = max(1, int(round(chunk_seconds * fps)))
    overlap_frames = max(0, int(round(overlap_seconds * fps)))
    ranges = []
    start = 0
    index = 0

    while start < total_frames:
        end = min(total_frames - 1, start + chunk_frames - 1)
        read_start = max(0, start - overlap_frames)

        ranges.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "read_start": read_start,
            }
        )

        start = end + 1
        index += 1

    return ranges

"""Spatial dependency intervals of the released Wan decoder tail."""


def stage_intervals(lo, hi):
    """Required half-open intervals at the middle and four upsample outputs."""
    lo, hi = lo // 2 - 1, (hi + 1) // 2 + 1
    intervals = [(lo, hi)]
    lo, hi = lo - 6, hi + 6
    intervals.append((lo, hi))
    for _ in range(3):
        lo, hi = (lo - 1) // 2 - 6, (hi + 2) // 2 + 6
        intervals.append((lo, hi))
    return intervals[::-1]


def viewport_plan(height, width, pad):
    """Centered 90x90 degree ERP rectangle, rounded outward to latent cells.

    Use full height throughout decoding; progressively restrict only width.
    All coordinates are in the globally padded ERP coordinate system.
    """
    y0, y1 = height // 4, (3 * height + 3) // 4
    x0, x1 = 3 * width // 8 + pad, (5 * width + 7) // 8 + pad
    bounds = (16 * y0, 16 * y1, 16 * x0, 16 * x1)
    crops = []
    for i, (lo, hi) in enumerate(stage_intervals(*bounds[2:])):
        scale = 2 ** min(i, 3)
        crops.append((max(0, lo), min((width + 2 * pad) * scale, hi)))
    return bounds, crops


def relative_interval(parent, child, scale):
    lo, hi = parent
    a, b = child
    a, b = a - scale * lo, b - scale * lo
    if not 0 <= a < b <= scale * (hi - lo):
        raise ValueError("width crop exceeds parent extent")
    return a, b

"""Exact integer spatial dependencies for the released Wan decoder tail."""


def required_interval(lo, hi):
    """Half-open output pixel interval -> post-middle latent interval.

    Unpatchify doubles spatial size; three upsample stages each have three
    two-convolution residual blocks then nearest-2x and a 3x3 conv.
    The final stage has three residual blocks, followed by a 3x3 head.
    """
    lo, hi = lo // 2, (hi + 1) // 2
    lo, hi = lo - 7, hi + 7
    for _ in range(3):
        lo, hi = (lo - 1) // 2 - 6, (hi + 2) // 2 + 6
    return lo, hi


def plan(height, width, pad):
    # Centered equatorial 90x90 degree ERP bounding rectangle, rounded
    # outward to whole latent cells. Coordinates include circular padding.
    y0, y1 = height // 4, (3 * height + 3) // 4
    x0, x1 = width * 3 // 8 + pad, (width * 5 + 7) // 8 + pad
    bounds = (16 * y0, 16 * y1, 16 * x0, 16 * x1)
    a, b = required_interval(*bounds[:2])
    c, d = required_interval(*bounds[2:])
    crop = (max(0, a), min(height, b), max(0, c), min(width + 2 * pad, d))
    return bounds, crop


def stage_intervals(lo, hi):
    """Required input intervals for middle output, up0..up3 output."""
    lo, hi = lo // 2 - 1, (hi + 1) // 2 + 1
    intervals = [(lo, hi)]  # head input
    lo, hi = lo - 6, hi + 6  # up3 input
    intervals.append((lo, hi))
    for _ in range(3):
        lo, hi = (lo - 1) // 2 - 6, (hi + 2) // 2 + 6
        intervals.append((lo, hi))
    return intervals[::-1]


def stage_crops(height, width, pad, bounds):
    """Global half-open rectangles at each of the five crop boundaries."""
    ys = stage_intervals(*bounds[:2])
    xs = stage_intervals(*bounds[2:])
    result = []
    for i, ((a, b), (c, d)) in enumerate(zip(ys, xs)):
        scale = 2 ** min(i, 3)
        result.append((max(0, a), min(height * scale, b),
                       max(0, c), min((width + 2 * pad) * scale, d)))
    return result


def relative_crop(parent, child, scale):
    a, b, c, d = parent
    y0, y1, x0, x1 = child
    rect = (y0-scale*a, y1-scale*a, x0-scale*c, x1-scale*c)
    if not (0 <= rect[0] < rect[1] <= scale*(b-a) and
            0 <= rect[2] < rect[3] <= scale*(d-c)):
        raise ValueError("child crop exceeds parent extent")
    return rect


def viewport_bounds(height, width, pad, rect):
    """Convert an unwrapped pixel rectangle to padded decoder coordinates."""
    y0, y1, x0, x1 = rect
    if not (0 <= y0 < y1 <= height*16 and 0 <= x0 < x1 <= width*16):
        raise ValueError("viewport rectangle must lie inside the original ERP")
    return y0, y1, x0+16*pad, x1+16*pad

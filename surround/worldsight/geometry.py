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

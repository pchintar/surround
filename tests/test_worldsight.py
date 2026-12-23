import unittest
from surround.worldsight.geometry import (plan, required_interval, stage_intervals,
    stage_crops, relative_crop, viewport_bounds)


class GeometryTests(unittest.TestCase):
    def test_dependencies(self):
        for lo in range(-16, 32):
            for hi in range(lo+1, lo+18):
                indices = {i//2 for i in range(lo, hi)}
                indices = {i+d for i in indices for d in range(-7, 8)}
                for _ in range(3):
                    indices = {(i+d)//2 for i in indices for d in (-1, 0, 1)}
                    indices = {i+d for i in indices for d in range(-6, 7)}
                self.assertEqual(required_interval(lo, hi), (min(indices), max(indices)+1))

    def test_960(self):
        self.assertEqual(plan(60, 120, 15),
                         ((240, 720, 960, 1440), (2, 58, 47, 103)))

    def test_unwrapped(self):
        bounds, crop = plan(60, 120, 0)
        self.assertEqual(bounds, (240, 720, 720, 1200))
        self.assertEqual(crop, (2, 58, 32, 88))

    def test_progressive_960(self):
        bounds, crop = plan(60, 120, 15)
        self.assertEqual(stage_crops(60, 120, 15, bounds),
                         [crop, (18, 102, 108, 192), (50, 190, 230, 370),
                          (113, 367, 473, 727), (119, 361, 479, 721)])

    def test_relative_crops(self):
        for y0, y1, x0, x1 in ((0, 1, 0, 1), (0, 960, 0, 1920),
                                (13, 571, 867, 991), (959, 960, 1919, 1920)):
            bounds = viewport_bounds(60, 120, 15, (y0,y1,x0,x1))
            crops = stage_crops(60, 120, 15, bounds)
            for i in range(4):
                relative_crop(crops[i], crops[i+1], 2 if i < 3 else 1)

    def test_integer_decoder_equivalence(self):
        def conv(x):
            padded = [0] + x + [0]
            return [padded[i] - 2*padded[i+1] + 3*padded[i+2]
                    for i in range(len(x))]
        def residual(x):
            delta = conv([max(0, v) for v in conv(x)])
            return [v+d for v,d in zip(x,delta)]
        def up(x):
            return [v for v in x for _ in range(2)]
        def group(x, scale):
            shortcut = x
            for _ in range(3):
                x = residual(x)
            if scale == 2:
                x = [v+s for v,s in zip(conv(up(x)),up(shortcut))]
            return x
        data = [((i*313)%71)-35 for i in range(60)]
        full = data
        for scale in (2,2,2,1):
            full = group(full,scale)
        full = up(conv(full))
        for lo,hi in ((0,1),(959,960),(13,437),(400,560),(0,960),(239,721)):
            intervals = [(max(0,a),min(60*2**min(i,3),b))
                         for i,(a,b) in enumerate(stage_intervals(lo,hi))]
            a,b = intervals[0]
            roi = data[a:b]
            for i,scale in enumerate((2,2,2,1)):
                roi = group(roi,scale)
                c,d = intervals[i+1]
                roi = roi[c-a*scale:d-a*scale]
                a,b = c,d
            roi = up(conv(roi))[lo-2*a:hi-2*a]
            self.assertEqual(roi,full[lo:hi])

if __name__ == "__main__":
    unittest.main()

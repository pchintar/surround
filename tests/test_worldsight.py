import unittest
from surround.worldsight.geometry import plan, required_interval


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


if __name__ == "__main__":
    unittest.main()

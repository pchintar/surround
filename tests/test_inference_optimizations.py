import unittest

from surround.inference_optimizations.geometry import stage_intervals, viewport_plan, relative_interval


class GeometryTests(unittest.TestCase):
    def test_960(self):
        bounds,crops=viewport_plan(60,120,15)
        self.assertEqual(bounds,(240,720,960,1440))
        self.assertEqual(crops,[(47,103),(108,192),(230,370),(473,727),(479,721)])

    def test_all_crop_boundaries(self):
        for h,w,pad in [(60,120,15),(90,180,23),(30,60,8),(60,120,0)]:
            bounds,crops=viewport_plan(h,w,pad)
            for i in range(4):
                relative_interval(crops[i],crops[i+1],2 if i<3 else 1)
            self.assertLessEqual(2*crops[-1][0],bounds[2])
            self.assertGreaterEqual(2*crops[-1][1],bounds[3])

    def test_integer_width_only_equivalence(self):
        def conv(x):
            p=[0]+x+[0]
            return [p[i]-2*p[i+1]+3*p[i+2] for i in range(len(x))]
        def residual(x):
            delta=conv([max(0,v) for v in conv(x)])
            return [v+d for v,d in zip(x,delta)]
        def up(x):
            return [v for v in x for _ in range(2)]
        def group(x,scale):
            skip=x
            for _ in range(3):
                x=residual(x)
            if scale==2:
                x=[v+s for v,s in zip(conv(up(x)),up(skip))]
            return x
        data=[((i*313)%71)-35 for i in range(150)]
        full=data
        for scale in (2,2,2,1):
            full=group(full,scale)
        full=up(conv(full))
        for lo,hi in ((0,1),(2399,2400),(13,437),(960,1440),(0,2400),(239,721)):
            intervals=[(max(0,a),min(150*2**min(i,3),b))
                       for i,(a,b) in enumerate(stage_intervals(lo,hi))]
            a,b=intervals[0]
            roi=data[a:b]
            for i,scale in enumerate((2,2,2,1)):
                roi=group(roi,scale)
                c,d=intervals[i+1]
                e,f=relative_interval((a,b),(c,d),scale)
                roi=roi[e:f]
                a,b=c,d
            roi=up(conv(roi))[lo-2*a:hi-2*a]
            self.assertEqual(roi,full[lo:hi])


if __name__=="__main__":
    unittest.main()


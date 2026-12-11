import unittest, sys, os, math, tracemalloc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmarks.generative as G
import benchmarks.reference as R
from survival.timeline import Grid
from survival.joint import build_state, joint_update

def seed24_state(grid):
    rates=tuple(tuple(tuple(math.log(G.TRUE_RATES[b][z][cc]) for cc in range(G.CAUSES))
                      for z in range(G.CLASSES)) for b in range(G.SEGMENTS))
    loss=tuple(tuple(math.log(G._loss_rate(z,b)) for z in range(G.CLASSES))
               for b in range(G.SEGMENTS))
    return build_state(grid,prior=G.TRUE_PRIOR,with_loss=True,causes=G.CAUSES,
                       log_rates=rates,log_loss=loss)

class Performance(unittest.TestCase):
    """Peak state of the production joint update stays under the reference.

    Timings: the production update is the faster of the two on this workload;
    only peak traced memory is asserted here, plus the generative timing is
    reported by ``benchmarks/generative.py``.
    """

    def test_peak_state_bounded(self):
        g=Grid(G.ENDS)
        rows,_=G.generate('worsening')
        state=seed24_state(g)
        tracemalloc.start()
        joint_update(state,g,rows,cutoff=16.0,workers=1)
        _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        tracemalloc.start()
        R.marginal(G.params(state),rows,g,16.0)
        _,ref_peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        self.assertLessEqual(peak,ref_peak)

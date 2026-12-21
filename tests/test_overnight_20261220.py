"""Count archived timing windows and exclude profiler-only calls and rejected data."""
from io import StringIO
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/audit_overnight_20261220.py"))


class AuditTests(unittest.TestCase):
    def test_units(self):
        # One timing record can contain copies, a segmented replay or several GEMMs.
        samples={"us":[1]*7,"batch":2}
        self.assertEqual(M["counts"](17,dict(samples,mode="transpose")),(0,1,7,0,0))
        self.assertEqual(M["counts"](20,dict(samples,mode="pack2")),(1,0,7,28,0))
        self.assertEqual(M["counts"](21,dict(samples,batch=1,plan="211",stages_us=[[1]*3]*7)),
                         (1,0,14,42,0))

    def test_snapshot(self):
        # Rebuild the fixed first 38 rounds from the included raw files.
        out=StringIO()
        M["write"](out)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-38.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,12240,280,94360,743120,304")

    def test_extended_snapshot(self):
        # Count standalone casts without counting them as GEMMs, and exclude failed Lt attempts.
        out=StringIO()
        M["write"](out,36)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-50.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,12492,280,102508,783776,372")

    def test_partial_snapshot(self):
        # Count joined consumers and four producers separately from the trace-only studies.
        out=StringIO()
        M["write"](out,42)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-62.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,13680,280,123928,924896,462")

    def test_gradient_delivery_snapshot(self):
        # Exclude the unprofiled controls around the paired traces and the post-only GEMMs.
        out=StringIO()
        M["write"](out,48)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-74.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,14112,280,139048,955136,642")

    def test_multi_snapshot(self):
        # Projection-only windows include P GEMMs for split and one for packed inputs.
        out=StringIO()
        M["write"](out,56)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-90.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,14784,280,162568,1236536,756")

    def test_upstream_snapshot(self):
        # Producer-only paths count upstream GEMMs and omit consumption and reductions.
        out=StringIO()
        M["write"](out,62)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-102.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,15936,280,202888,2423736,1044")

    def test_batching_snapshot(self):
        # Count the actual API calls, with one extra downstream GEMM in each full chain.
        out=StringIO()
        M["write"](out,68)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-114.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,16896,280,236488,3008376,1284")

    def test_clip_precision_snapshot(self):
        # Fixed inputs contribute one verification per mode, stage and order seed.
        out=StringIO()
        M["write"](out,76)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-130.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,17488,280,257208,3014536,1466")

    def test_inplace_clip_snapshot(self):
        # Pure clipping restores its inputs before each start event.
        out=StringIO()
        M["write"](out,84)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-146.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,18096,280,278488,3025176,1618")

    def test_adamw_snapshot(self):
        # Count only in-window GEMMs, ignoring extra paired output checks.
        out=StringIO()
        M["write"](out,92)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-162.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,18584,280,295568,3028116,1740")

    def test_trajectory_snapshot(self):
        # Include checkpoints and account for the forward GEMM only in closed-loop runs.
        out=StringIO()
        M["write"](out,100)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-178.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,19224,280,302048,3307116,1824")

    def test_graph_snapshot(self):
        # Count graph steps, skip data generation, never double count wall samples.
        out=StringIO()
        M["write"](out,108)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-194.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,19816,280,303608,3829356,1876")

    def test_lt_snapshot(self):
        # Count two logical GEMMs per step even when one uses split-K.
        out=StringIO()
        M["write"](out,116)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-210.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,20408,280,305768,4505196,1948")

    def test_feedback_snapshot(self):
        # Paired gradient probes and schedule checks do not create additional windows.
        out=StringIO()
        M["write"](out,126)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-230.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,21448,280,307328,6901356,2000")

    def test_packed_view_snapshot(self):
        # Count dX exactly once regardless of the number of output slots.
        out=StringIO()
        M["write"](out,144)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-266.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,23328,280,310148,11785836,2094")

    def test_boundary_snapshot(self):
        # dW with a tail outer product still issues just one library GEMM.
        out=StringIO()
        M["write"](out,162)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-302.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,26168,280,314408,21600876,2236")

    def test_tail_snapshot(self):
        out=StringIO()
        M["write"](out,178)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-334.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,28248,280,317528,28789356,2340")

    def test_cycle_snapshot(self):
        # Multiply by total useful rows across the cycle, not the last slot length.
        out=StringIO()
        M["write"](out,196)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-370.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,30728,280,321248,37360236,2464")

    def test_lookup_snapshot(self):
        # Include all randomized short windows, but not capture warmups.
        out=StringIO()
        M["write"](out,216)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-410.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,34008,280,325188,42775596,2530")

    def test_two_layers_snapshot(self):
        out=StringIO()
        M["write"](out,234)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-446.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,34768,280,326328,47153196,2568")

    def test_relu_snapshot(self):
        # ReLU and the backward mask add pointwise work but no extra GEMM.
        out=StringIO()
        M["write"](out,252)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-482.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,35768,280,327828,52913196,2618")

    def test_stop_snapshot(self):
        # Add timed training prefixes and exactly two validation GEMMs per decision.
        out=StringIO()
        M["write"](out,268)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-514.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,43648,280,336028,63083006,2650")

    def test_resident_batches_snapshot(self):
        # Rotating graphs do not change the number of steps per window.
        out=StringIO()
        M["write"](out,282)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-542.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,44648,280,337528,68843006,2700")

    def test_first_window_snapshot(self):
        # Include one initial timed trajectory for each seed and case.
        out=StringIO()
        M["write"](out,298)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-574.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,45704,280,339064,74741246,2748")

    def test_dual_window_snapshot(self):
        # Device copies and waits add no extra GEMMs.
        out=StringIO()
        M["write"](out,308)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-594.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,46760,280,340600,80639486,2796")

    def test_nonrepeat_snapshot310(self):
        # Device copies and waits add no extra GEMMs.
        out=StringIO()
        M["write"](out,310)
        self.assertEqual(out.getvalue(),(ROOT/"reports/overnight-20261220-r01-598.csv").read_text())
        self.assertEqual(out.getvalue().splitlines()[-1],"total,46936,280,340856,81622526,2804")

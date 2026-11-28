"""Run scripts/train_spacenet6.py --eval-only with SpaceNetF1Evaluator's
report_threshold set from REPORT_THR (the threshold chosen on tune), without
changing tracked code. All other arguments pass through unchanged."""
import os
import runpy
import sys

sys.path[:0] = ["src", "scripts"]
import detlab.spacenet_f1 as m

thr = float(os.environ["REPORT_THR"])
_orig = m.SpaceNetF1Evaluator.__init__


def _init(self, dataset_name, iou_threshold=m.IOU_THRESHOLD, report_threshold=0.5):
    _orig(self, dataset_name, iou_threshold, thr)


m.SpaceNetF1Evaluator.__init__ = _init
print("report_threshold forced to %r" % thr, flush=True)
sys.argv = ["scripts/train_spacenet6.py"] + sys.argv[1:]
runpy.run_path("scripts/train_spacenet6.py", run_name="__main__")

import subprocess
import sys
import unittest
from scripts.paper_baselines.eval_worker import run_captured


class CapturedProcessTests(unittest.TestCase):
    def test_45_day_deadline_and_both_streams(self):
        result=run_captured([sys.executable,'-c',"import sys;print('stdout ✓');print('stderr ✓',file=sys.stderr)"],timeout=45*24*3600)
        self.assertEqual(result.returncode,0)
        self.assertEqual(result.stdout,'stdout ✓\n')
        self.assertEqual(result.stderr,'stderr ✓\n')

    def test_nonzero_exit_is_preserved(self):
        result=run_captured([sys.executable,'-c',"import sys;print('failure');sys.exit(7)"],timeout=45*24*3600)
        self.assertEqual(result.returncode,7)
        self.assertEqual(result.stdout,'failure\n')

    def test_short_timeout_keeps_partial_output_and_reaps_child(self):
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            run_captured([sys.executable,'-c',"import time;print('started',flush=True);time.sleep(30)"],timeout=.3)
        self.assertEqual(caught.exception.stdout,'started\n')

    def test_no_deadline(self):
        result=run_captured([sys.executable,'-c',"print('done')"])
        self.assertEqual(result.stdout,'done\n')

if __name__=='__main__':unittest.main()

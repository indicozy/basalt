"""The expert grid's lease: XEXP 1 is sent on a poll, XEXP 0 when the output pump finds the lease expired."""
import io
import threading
import time
import unittest

from serve.engine.process import ProcessEngine


class FakeProc:
    def __init__(self, stdout=(), stdin=None):
        self.stdout = list(stdout)
        self.stdin = io.StringIO() if stdin is None else stdin

    def poll(self):
        return None


def engine_with(info, stdout=()):
    eng = ProcessEngine("fake", [], lazy=True)
    run = eng._run
    run.proc, run.ended = FakeProc(stdout), False
    run.info = dict(info)
    return eng, run


class ExpertGridLease(unittest.TestCase):
    def test_an_expired_lease_writes_xexp_0_once(self):
        eng, run = engine_with({"expert_grid": 1}, ["XEXP 1 4 0123 1,0,0,0\n", "XEXP 1 4 = 0,1,0,0\n"])
        run.grid_on, run.grid_until = True, 0.0
        run.read_output(run.proc, threading.Condition())
        self.assertEqual(run.proc.stdin.getvalue(), "XEXP 0\n")
        self.assertFalse(run.grid_on)
        self.assertEqual(run.console.expert_grid()["lookups"], "1,1,,")   # the lines still fed the grid

    def test_a_live_lease_writes_nothing(self):
        eng, run = engine_with({"expert_grid": 1}, ["XEXP 1 4 0123 1,0,0,0\n"])
        run.grid_on, run.grid_until = True, time.monotonic() + 100.0
        run.read_output(run.proc, threading.Condition())
        self.assertEqual(run.proc.stdin.getvalue(), "")
        self.assertTrue(run.grid_on)

    def test_a_second_poll_sends_no_second_xexp_1(self):
        eng, run = engine_with({"expert_grid": 1})
        first = eng.expert_grid()
        second = eng.expert_grid()
        self.assertEqual(run.proc.stdin.getvalue(), "XEXP 1\n")
        self.assertTrue(run.grid_on)
        self.assertGreater(run.grid_until, time.monotonic())
        self.assertEqual((first, second), ({"supported": True, "grid": None}, {"supported": True, "grid": None}))

    def test_no_expert_grid_fact_writes_nothing_and_is_unsupported(self):
        eng, run = engine_with({"left": 1})
        self.assertEqual(eng.expert_grid(), {"supported": False, "grid": None})
        self.assertEqual(run.proc.stdin.getvalue(), "")
        self.assertFalse(run.grid_on)

    def test_a_poll_after_the_engine_was_turned_off_arms_it_again(self):
        eng, run = engine_with({"expert_grid": 1}, ["XEXP 1 4 0123 1,0,0,0\n"])
        run.grid_on, run.grid_until = True, 0.0
        run.read_output(run.proc, threading.Condition())      # the lease ran out: XEXP 0 goes out, the flag clears
        self.assertEqual(run.proc.stdin.getvalue(), "XEXP 0\n")
        run.ended, run.proc.stdin = False, io.StringIO()      # the same run, its pipe still open for a new poll
        eng.expert_grid()
        self.assertEqual(run.proc.stdin.getvalue(), "XEXP 1\n")
        self.assertTrue(run.grid_on)


if __name__ == "__main__":
    unittest.main()

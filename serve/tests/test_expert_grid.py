"""The expert grid's two leases: a live viewer holds level 2 (XEXP 2, the XHOT lines too), a poll level 1 (XEXP 1).
The engine is sent a level only when it changes; the output pump steps it down when a lease runs out."""
import io
import threading
import unittest

from serve.engine.process import ProcessEngine


class FakeProc:
    def __init__(self, stdout=(), stdin=None):
        self.stdout = list(stdout)
        self.stdin = io.StringIO() if stdin is None else stdin

    def poll(self):
        return None


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def engine_with(info, stdout=()):
    eng = ProcessEngine("fake", [], lazy=True)
    run = eng._run
    run.proc, run.ended = FakeProc(stdout), False
    run.info = dict(info)
    run.now = Clock()
    return eng, run


def pump(run, *lines):
    """The output pump reads these engine lines now (the clock is where the test put it)."""
    run.proc.stdout = list(lines)
    run.ended = False
    run.read_output(run.proc, threading.Condition())
    run.ended = False                                           # the reader marks the run ended when its input is done


def sent(run):
    return run.proc.stdin.getvalue()


class ExpertGridLease(unittest.TestCase):
    def test_live_2_then_poll_1_then_0_with_an_injected_clock(self):
        eng, run = engine_with({"expert_grid": 2})
        clk = run.now
        eng.expert_grid(live=True)                              # live lease to t0+3
        self.assertEqual((sent(run), run.grid_level), ("XEXP 2\n", 2))
        clk.t += 2.0
        eng.expert_grid()                                       # poll lease to t0+5; the live one still holds
        self.assertEqual(sent(run), "XEXP 2\n")
        clk.t += 1.5                                            # t0+3.5: live out, poll holds: step down to 1
        pump(run, "XEXP 2 2 0123 0123 1,0,0,0")
        self.assertEqual(sent(run), "XEXP 2\nXEXP 1\n")
        self.assertEqual(run.grid_level, 1)
        clk.t += 1.5                                            # t0+5: poll out too: 0, once
        pump(run, "XEXP 1 4 0123 0123 1,0,0,0")
        pump(run, "XEXP 1 4 = = 0,1,0,0")
        self.assertEqual(sent(run), "XEXP 2\nXEXP 1\nXEXP 0\n")
        self.assertEqual(run.grid_level, 0)

    def test_a_live_viewer_and_a_poller_together(self):
        eng, run = engine_with({"expert_grid": 2})
        clk = run.now
        first = eng.expert_grid(live=True)                      # live lease to t0+3
        second = eng.expert_grid()                              # a poll while the live viewer holds: nothing new sent
        self.assertEqual(sent(run), "XEXP 2\n")
        self.assertEqual((first["supported"], second["supported"]), (True, True))
        for _ in range(2):                                      # the stream renews each second, the poll too
            clk.t += 1.0
            eng.expert_grid(live=True)
            eng.expert_grid()
        clk.t += 1.0                                            # t0+3: both still hold
        pump(run, "XHOT 2 2 2:5,2", "XEXP 2 2 0023 01.. ,5,,12")  # the XHOT lines reach the console at level 2
        self.assertEqual(run.console.hot_since(0, 0)[0][1], "2 2 2:5,2")
        self.assertEqual(sent(run), "XEXP 2\n")
        eng.expert_grid()                                       # only the poll renews now: its lease to t0+6
        clk.t += 2.5                                            # t0+5.5: the live lease is out, the poll holds
        pump(run, "XHOT 2 2 1")
        self.assertEqual(sent(run), "XEXP 2\nXEXP 1\n")
        clk.t += 1.0                                            # t0+6.5: nobody holds it now
        pump(run, "XEXP 1 2 = = 1,0,0,0")
        self.assertEqual(sent(run), "XEXP 2\nXEXP 1\nXEXP 0\n")

    def test_an_engine_that_says_grid_1_never_gets_xexp_2(self):
        eng, run = engine_with({"expert_grid": 1})
        result = eng.expert_grid(live=True)
        self.assertEqual(sent(run), "XEXP 1\n")
        self.assertEqual(run.grid_level, 1)
        self.assertTrue(result["supported"])
        run.now.t += 4.0
        pump(run, "XEXP 1 4 0123 0123 1,0,0,0")                # the lease ran out: 0
        self.assertEqual(sent(run), "XEXP 1\nXEXP 0\n")

    def test_an_expired_lease_writes_xexp_0_once(self):
        eng, run = engine_with({"expert_grid": 1})
        run.grid_level, run.grid_until = 1, 0.0
        pump(run, "XEXP 1 4 0123 0123 1,0,0,0", "XEXP 1 4 = = 0,1,0,0")
        self.assertEqual(sent(run), "XEXP 0\n")
        self.assertEqual(run.grid_level, 0)
        self.assertEqual(run.console.expert_grid()["lookups"], "1,1,,")   # the lines still fed the grid

    def test_a_live_lease_writes_nothing(self):
        eng, run = engine_with({"expert_grid": 1})
        run.grid_level, run.grid_until = 1, run.now() + 100.0
        pump(run, "XEXP 1 4 0123 0123 1,0,0,0")
        self.assertEqual(sent(run), "")
        self.assertEqual(run.grid_level, 1)

    def test_a_second_poll_sends_no_second_xexp_1(self):
        eng, run = engine_with({"expert_grid": 1})
        first = eng.expert_grid()
        second = eng.expert_grid()
        self.assertEqual(sent(run), "XEXP 1\n")
        self.assertEqual(run.grid_level, 1)
        self.assertGreater(run.grid_until, run.now())
        self.assertEqual((first, second), ({"supported": True, "grid": None}, {"supported": True, "grid": None}))

    def test_no_expert_grid_fact_writes_nothing_and_is_unsupported(self):
        eng, run = engine_with({"left": 1})
        self.assertEqual(eng.expert_grid(), {"supported": False, "grid": None})
        self.assertEqual(eng.expert_grid(live=True), {"supported": False, "grid": None})
        self.assertEqual(sent(run), "")
        self.assertEqual(run.grid_level, 0)

    def test_a_poll_after_the_engine_was_turned_off_arms_it_again(self):
        eng, run = engine_with({"expert_grid": 1})
        run.grid_level, run.grid_until = 1, 0.0
        pump(run, "XEXP 1 4 0123 0123 1,0,0,0")                 # the lease ran out: XEXP 0 goes out
        self.assertEqual(sent(run), "XEXP 0\n")
        run.ended, run.proc.stdin = False, io.StringIO()        # the same run, its pipe still open for a new poll
        eng.expert_grid()
        self.assertEqual(sent(run), "XEXP 1\n")
        self.assertEqual(run.grid_level, 1)


if __name__ == "__main__":
    unittest.main()

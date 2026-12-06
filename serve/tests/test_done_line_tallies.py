"""The request's closing log line always shows the expert hit and PCIe tallies, "-" when the engine sent none."""
import unittest

from serve.service import done_line


class DoneLineTallies(unittest.TestCase):
    def test_no_tally_from_the_engine_prints_dashes(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0)
        self.assertTrue(line.startswith("[server] s1 done  "))
        self.assertIn("hit=-  pcie=-", line)

    def test_a_tally_prints_its_percentages(self):
        line = done_line(1, 10, 5, "stop", False, None, None, 0.0, None, 0.5, 0.25)
        self.assertIn("hit=50.0%  pcie=25.0%", line)
        self.assertTrue(line.startswith("[server] s2 done  "))

    def test_hit_without_pcie_still_shows_both(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0, None, 0.9, None)
        self.assertIn("hit=90.0%  pcie=-", line)

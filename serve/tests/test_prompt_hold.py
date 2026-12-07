"""A solo request's text prompt held by the engine under a handle: the wrap-up's extra ids ride after the handle, the
held copy is freed at request end, and a hold the engine refuses falls back to the text as before."""
import unittest

from serve.engine.process import EngineDied, ProcessEngine
from serve.prompt import Continued, PromptText
from serve.util.text import ByteTokenizer


def prompt(text="hello there", holdable=True):
    p = PromptText(ByteTokenizer(), text)
    p.holdable = holdable
    return p


class FakeEngine:
    """The part of ProcessEngine that holds and frees prompts."""

    def __init__(self):
        self.gen = 1
        self.freed = []
        self.held = []

    def alive(self):
        return True

    def free_held(self, handle, gen):
        self.freed.append((handle, gen))


class PromptHoldTests(unittest.TestCase):
    def test_unheld_text_adds_ids_as_before(self):
        p = prompt()
        out = p + [1, 2]
        self.assertIsInstance(out, list)
        self.assertEqual(out, p.ids() + [1, 2])

    def test_held_text_adds_continued(self):
        p = prompt()
        eng = FakeEngine()
        p.n = len(p.ids())
        p.hold = (eng, 7, 1)
        out = p + [5, 6]
        self.assertIsInstance(out, Continued)
        self.assertEqual(len(out), p.n + 2)
        self.assertEqual(out.ids(), p.ids() + [5, 6])

    def test_continued_adds_stay_continued(self):
        p = prompt()
        p.n = len(p.ids())
        p.hold = (FakeEngine(), 7, 1)
        out = (p + [1]) + [2, 3]
        self.assertIsInstance(out, Continued)
        self.assertIs(out.base, p)
        self.assertEqual(out.extra, [1, 2, 3])

    def test_release_frees_once(self):
        p = prompt()
        eng = FakeEngine()
        p.n = len(p.ids())
        p.hold = (eng, 7, 1)
        (p + [1]).release()
        p.release()
        self.assertEqual(eng.freed, [(7, 1)])
        self.assertIsNone(p.hold)


class HeldSoloTests(unittest.TestCase):
    def engine(self, hold_ok=True):
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.info = {"text_prompt": 1}
        eng.batch = 0
        eng.gen = 1
        eng.alive = lambda: True
        self.sent = []
        self.holds = 0

        def hold(base, embeddings):
            self.holds += 1
            if not hold_ok:
                raise ValueError("PROMPT ERR refused")
            return 9, len(base.ids())

        eng._hold_prompt = hold
        eng._send = lambda line: self.sent.append(line)
        return eng

    def test_holds_once_then_reuses_handle(self):
        eng = self.engine()
        p = prompt()
        self.assertEqual(eng._held_solo(p, None), (9, []))
        self.assertEqual(eng._held_solo(p + [4], None)[0], 9)
        self.assertEqual(self.holds, 1)
        self.assertEqual(eng._held_solo(p + [4], None)[1], [4])

    def test_no_budget_sends_no_prompt(self):
        eng = self.engine()
        p = prompt(holdable=False)
        self.assertIsNone(eng._held_solo(p, None))
        self.assertEqual(self.holds, 0)
        self.assertEqual(self.sent, [])
        self.assertIsNone(p.hold)

    def test_restart_holds_again(self):
        eng = self.engine()
        p = prompt()
        eng._held_solo(p, None)
        eng.gen = 2
        eng._held_solo(p, None)
        self.assertEqual(self.holds, 2)

    def test_refused_hold_returns_none(self):
        eng = self.engine(hold_ok=False)
        self.assertIsNone(eng._held_solo(prompt(), None))

    def test_engine_died_propagates(self):
        eng = self.engine()

        def dead(base, embeddings):
            raise EngineDied("gone")

        eng._hold_prompt = dead
        with self.assertRaises(EngineDied):
            eng._held_solo(prompt(), None)

    def test_free_held_sends_pfree_and_ignores_stale_gen(self):
        eng = self.engine()
        eng.free_held(9, 1)
        eng.free_held(9, 0)
        self.assertEqual(self.sent, ["PFREE 9"])


if __name__ == "__main__":
    unittest.main()

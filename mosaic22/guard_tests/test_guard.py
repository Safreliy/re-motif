"""Run Python -B test_guard.py /path/to/guard.py against the actual queue guard."""
import importlib.util
import sys
import unittest
from pathlib import Path

path = Path(sys.argv.pop(1)) if __name__ == "__main__" and len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'ops/guard.py'
sys.path.insert(0,str(path.resolve().parent))
def reload_guard():
    spec = importlib.util.spec_from_file_location('xxii_guard', path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m

g = reload_guard()
budget = dict(required_tokens=64, timeout_s=180, remaining_s=3600, tasks=20, fixed_s=15)
def row(stop='fixed', tokens=64, elapsed_s=25, **extra):
    return dict(stop=stop, tokens=tokens, elapsed_s=elapsed_s, **extra)

class Guard(unittest.TestCase):
    def test_budget(self):
        pilots = [row() for _ in range(3)]
        self.assertGreaterEqual(g.admit(pilots,**budget),640)
        self.assertRaises(RuntimeError,g.admit,pilots[:2],**budget)
        self.assertRaises(RuntimeError,g.admit,pilots,**dict(budget,remaining_s=639))
        for key in budget:
            for v in [-1, float('nan'),float('inf')]:
                with self.subTest(key=key,v=v):
                    self.assertRaises(ValueError,g.admit,pilots,**dict(budget,**{key:v}))
    def test_first_slow(self):
        for r in [row('pilot_cap',3,81),row('fixed',3,81),row('timeout',6,180)]:
            with self.subTest(r=r):
                self.assertRaises(RuntimeError,g.early_reject,r,**budget)
                self.assertRaises(RuntimeError,g.admit,[r]*3,**budget)
    def test_pilots(self):
        for bad in [row('fixed',63), row('token_limit',3), row('eos',0), row('eos',1,151), row('oom')]:
            with self.subTest(r=bad):
                self.assertRaises(RuntimeError,g.admit,[row(),row(),bad],**budget)
    def test_live(self):
        t = row('timeout',6,180)
        good = [row('eos',12) for _ in range(8)]
        g.check_live([t]+good)
        for history in [[t]+good+[t],good+[t,t],[row('oom')],[row('binding_lost')],[row('system_error')],[row('watchdog')],[row('eos',0)]]:
            with self.subTest(history=history):
                self.assertRaises(RuntimeError,g.check_live,history)
                self.assertRaises(RuntimeError,reload_guard().check_live,history)
    def test_match(self):
        g.check_live([row(token_match=True)],require_match=True)
        for r in [row(),row(token_match=False),row(token_match='true'),row(token_match=1)]:
            with self.subTest(r=r):
                self.assertRaises(RuntimeError,g.check_live,[r],require_match=True)
                self.assertRaises(RuntimeError,reload_guard().check_live,[r],require_match=True)

if __name__=='__main__':
    unittest.main(verbosity=2)

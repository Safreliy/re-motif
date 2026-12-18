"""Only log parsing. No synthetic metrics enter experiment summaries."""
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from .network_audit import latest,validate


class Audit(unittest.TestCase):
    def test_restart(self):
        with TemporaryDirectory() as root:
            log = Path(root)/'test.jsonl'
            log.write_bytes(b'')
            self.assertEqual(list(validate(log)),[])
            pre = b'{"event":"start","pid":1}\n'
            retry = b'{"event":"start","pid":2,"args":{"depth":40}}\n'
            log.write_bytes(pre+retry+b'{"event":')
            self.assertEqual([r['pid'] for r in latest(log)],[2])
            self.assertEqual(list(validate(log)),[])
            log.write_bytes(pre+b'{broken}\n'+retry)
            with self.assertRaises(json.JSONDecodeError):
                latest(log)

    def test_time_windows(self):
        from .device_audit import intervals
        events = [dict(event='start',utc_ns=11),dict(event='loaded',utc_ns=12),
                  dict(event='total',corpus='pilot',utc_ns=13),dict(event='prompt',utc_ns=15),
                  dict(event='bench',context=64,rep=0,utc_ns=16)]
        self.assertEqual(list(intervals(events)),[('all',11,16),('loaded',11,12),
                                                 ('pilot',12,13),('bench_64_0',15,16)])

    def test_operator_handoff(self):
        from .network_audit import logs,resolve
        with TemporaryDirectory() as root:
            old,new = Path(root)/'a',Path(root)/'b'
            old.mkdir()
            new.mkdir()
            name = 'infer_q214.jsonl'
            for path in [old/name,new/name,old/'bank.json',old/'infer_pdh.jsonl']:
                path.touch()
            self.assertEqual(logs((old,new)),[old/'infer_pdh.jsonl',new/name])
            self.assertEqual(resolve((old,new),'bank.json'),old/'bank.json')

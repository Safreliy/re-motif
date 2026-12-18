import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from mosaic19.report import build


class ReportTests(unittest.TestCase):
    def test_ple_pair_requires_matched_configuration(self):
        teacher={'rows':[dict(id=1,domain='docs')],'prose':{'rows':[dict(id=2,domain='book')]}}
        def run(bits,**kw):
            args=dict(ple=bits,dense=4,tag=str(bits),**kw)
            return [dict(event='start',args=args)]+[
                dict(event='dev',id=i,token_sha256=str(i),targets=255,nll=100.,corpus=domain)
                for i,domain in enumerate(('pilot','prose'),1)]
        self.assertEqual(build.ple_pair(teacher,run(0,ordered_bank=False),run(1)),
                         ['+0.00% [+0.00, +0.00]']*2)
        for bad in [run(0),run(1,compact_ple=True),run(1,ordered_bank=True)]:
            with self.assertRaises(ValueError):
                build.ple_pair(teacher,run(0),bad)

    def test_gpu_pairing(self):
        docs=[dict(id=i,domain='docs',token_sha256=str(i),
                   metrics={'teacher':dict(targets=255,nll=100.)}) for i in (1,2)]
        rows=[dict(id=i,corpus='pilot',token_sha256=str(i),targets=255,nll=100.) for i in (2,1)]
        def score(data):
            return build.paired_growth({'rows':docs},data,'pilot')
        self.assertEqual(score(rows),'+0.00% [+0.00, +0.00]')
        for bad in (rows[:1],rows[:1]*2,[rows[0],dict(rows[1],targets=254)],
                    [rows[0],dict(rows[1],token_sha256='wrong')]):
            with self.assertRaises(ValueError):
                score(bad)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'report'
        self.root.mkdir()
        shutil.copy(build.ROOT/'reference.json', self.root)
        shutil.copy(build.ROOT/'pilot_v1.json', self.root)
        patcher = patch.object(build, 'ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.root/'source.json').write_bytes(b'{}')
        self.record = dict(area='A',stage='pilot',run='mock',scope='one',split='dev',
                           method='<script>',metric='error',value=0.02,unit='ratio',
                           source='source.json',sha256=sha256(b'{}').hexdigest())

    def write(self, *records):
        (self.root/'evidence.jsonl').write_text(
            ''.join(json.dumps(r)+'\n' for r in records),encoding='utf8')

    def test_roundtrip(self):
        self.write(self.record)
        files = build.build()
        csvdata = files[self.root/'metrics.csv']
        self.assertEqual(list(csv.DictReader(io.StringIO(csvdata))),
                         [{k:str(v) for k,v in self.record.items()}])
        html = files[self.root.parent/'REPORT-MOSAIC-19.html']
        self.assertNotIn('<script>',html)
        self.assertIn('&lt;script&gt;',html)
        self.assertEqual(build.build(),files)

    def test_reject_invalid(self):
        for change in [dict(value=float('nan')),dict(value=True),dict(stage='test'),
                       dict(sha256='bad'),dict(source='../outside'),dict(area='X'),
                       dict(run=' '),dict(unexpected='field')]:
            with self.subTest(change=change):
                self.write(self.record | change)
                with self.assertRaises(ValueError):
                    build.build()

    def test_no_duplicates(self):
        self.write(self.record,self.record | dict(value=0.03))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            build.build()

    def test_inventory_sum(self):
        self.write()
        path = self.root/'reference.json'
        data = json.loads(path.read_text(encoding='utf8'))
        data['tensor_bytes'] += 1
        path.write_text(json.dumps(data),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'inventory'):
            build.build()


class ImportTests(unittest.TestCase):
    def test_controls(self):
        from mosaic19.report.import_summary import extract_lines
        record = dict(layer=0,split='dev',method='q4',bytes=100,
                      docs={'a':[1,2,2,3],'b':[0,2,1,1]},expert_nmse=.25,moe_nmse=.75)
        self.assertEqual(len(list(extract_lines([record]))),3)
        with self.assertRaisesRegex(ValueError,'totals'):
            list(extract_lines([record | dict(moe_nmse=.5)]))

    def test_maps(self):
        from mosaic19.report.import_summary import extract
        records = list(extract(dict(layer='L00',maps={'k':[.1,.2]},pairs={})))
        self.assertEqual([(r[2],r[5]) for r in records],[('calibration',.1),('dev',.2)])

    def test_long_windows(self):
        from mosaic19.report.import_summary import extract
        w = dict(start=0,stop=2,slots=16,ref=10,errors={'176':1})
        d = dict(rows=[dict(tokens=2,windows=[w])])
        self.assertEqual(list(extract(d))[0][5],.1)
        w['slots'] -= 1
        with self.assertRaisesRegex(ValueError,'count'):
            list(extract(d))

    def test_replay_pairing(self):
        from mosaic19.report.import_summary import replay
        report = json.loads((build.ROOT/'sources/replay/ops_residual.json').read_bytes())
        self.assertEqual(len(list(replay(report))),63)
        report['rows'][0]['token_sha'] = 'mismatch'
        with self.assertRaisesRegex(ValueError,'teacher mismatch'):
            list(replay(report))

    def test_timing_excludes_warmup(self):
        from mosaic19.report.import_summary import extract_lines
        path = build.ROOT/'sources/long4/ops_cache4.jsonl'
        rows = list(map(json.loads,path.read_bytes().splitlines()))
        original = list(extract_lines(rows))
        for row in rows:
            if row.get('rep')==-1:
                row['step_ms'] = 1e6
        self.assertEqual(original,list(extract_lines(rows)))
        with self.assertRaisesRegex(ValueError,'incomplete'):
            list(extract_lines(rows[:-1]))

    def test_prefix_profile(self):
        from mosaic19.report.import_summary import extract_lines
        path = build.ROOT/'sources/prefix16/infer_slice16.jsonl'
        records = list(map(json.loads,path.read_bytes().splitlines()))
        self.assertEqual(len(list(extract_lines(records))),16)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            list(extract_lines(records[:-1]))
        with self.assertRaisesRegex(ValueError,'layer'):
            list(extract_lines([r for r in records if r.get('layer')!=10]))
        bad = next(r for r in records if r['event']=='forced')
        bad['seen'] -= 1
        with self.assertRaisesRegex(ValueError,'count'):
            list(extract_lines(records))


class NetworkEvidenceTests(unittest.TestCase):
    def test_network_rejects_duplicate_docs_and_changed_nll(self):
        from mosaic19.report.import_summary import extract
        path = build.ROOT/'sources/network/network_full176.json'
        data = json.loads(path.read_bytes())
        before = list(extract(data))
        self.assertEqual(sum(r[4]=='ppl' for r in before), 6)
        data['rows'][0]['metrics']['bank40']['nll'] += 1
        with self.assertRaisesRegex(ValueError, 'ppl'):
            list(extract(data))
        data['rows'].append(data['rows'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            list(extract(data))

    def test_full_gpu_rejects_missing_rep_and_mixed_pid(self):
        from mosaic19.report.import_summary import extract_lines
        path = build.ROOT/'sources/gpu/infer_dp6ple1.jsonl'
        records = list(map(json.loads,path.read_bytes().splitlines()))
        self.assertTrue(list(extract_lines(records)))
        with self.assertRaisesRegex(ValueError, 'decode counts'):
            list(extract_lines(records[:-1]))
        records[-1]['pid'] += 1
        with self.assertRaisesRegex(ValueError, 'PID'):
            list(extract_lines(records))

    def test_intervals_not_clipped(self):
        with self.assertRaisesRegex(ValueError, 'outside panel'):
            build.growth_chart([(0, 'dev', 24, [('q2/q3',16,10,24.16)])])

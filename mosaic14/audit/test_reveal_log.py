import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .reveal_log import check_log,sha
else:
    from reveal_log import check_log,sha


class Queue(unittest.TestCase):
    def test_before_and_after(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = json.dumps({'runs':[{'name':'model'}]}).encode()
            digest = sha(plan)
            (root/'freeze.json').write_bytes(plan)
            (root/'freeze.log').write_text(digest+'\n')
            (root/'freeze.rc').write_text('0')
            events = root/'events.jsonl'
            shared = ['--root','raw','--sealed','sealed2']
            freeze = ['src/freeze.py',*shared,'--list','ids.json','--out','raw/freeze.json']
            reveal = ['src/reveal.py',*shared,'--freeze','raw/freeze.json','--sha',digest]
            rows = [[1,'start','freeze',12,freeze],[2,'end','freeze',0]]
            def save():
                events.write_text('\n'.join(map(json.dumps,rows)))
            save()
            self.assertFalse(check_log(root,digest,before=True)['reveal_started'])
            rows.extend([[3,'start','reveal',15,reveal],[6,'end','reveal',0]])
            save()
            with self.assertRaisesRegex(ValueError,'events'):
                check_log(root,digest,before=True)
            (root/'model').mkdir()
            file = root/'model/sealed.jsonl'
            file.write_text(json.dumps(dict(name='model',freeze_sha256=digest,utc_epoch=5,eval_s=1)))
            (root/'reveal.log').write_text('model '+sha(file.read_bytes())+'\n')
            (root/'reveal.rc').write_text('0')
            self.assertEqual(check_log(root,digest)['checked_scores'],1)
            reveal[-1] = '0'*64
            save()
            with self.assertRaisesRegex(ValueError,'queue command'):
                check_log(root,digest)
            reveal[-1] = digest
            save()
            file.write_text('{}')
            with self.assertRaisesRegex(ValueError,'score file hash'):
                check_log(root,digest)
            rows.extend(rows[-2:])
            save()
            with self.assertRaisesRegex(ValueError,'events'):
                check_log(root,digest)

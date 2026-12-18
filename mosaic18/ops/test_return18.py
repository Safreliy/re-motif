"""Check the framing before involving any real GPU or evaluation process."""
import contextlib
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import return18


class ReturnTest(unittest.TestCase):
    def test_transport(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            block = b'x' * 4096
            path = Path('runs/b180712/result.json')
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(sha256=hashlib.sha256(block).hexdigest(),
                    checkpoint_space=dict(file_bytes=len(block)))))
            args = ['return18.py','smoke','runs','test','--stdin','b180712']
            part = Path('return18-smoke-0.part')
            with patch.object(sys,'argv',args), patch.object(return18.subprocess,'run') as run:
                part.write_bytes(b'y'*len(block))
                with self.assertRaises(ValueError):
                    return18.main()
                run.assert_not_called()
                part.write_bytes(block)
                return18.main()
                self.assertEqual(run.call_args.kwargs['input'], struct.pack('<Q',len(block))+block)
                self.assertFalse(part.exists())


if __name__ == '__main__':
    unittest.main()

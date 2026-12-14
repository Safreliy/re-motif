from base64 import b64encode
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from .codec import browser
from .fixture import fixture


def check(blob,task,rgb,cls,kernel,weight,disable=-1):
    args = dict(payload=browser(blob,task),task=task,rgb=rgb,cls=cls,kernel=kernel,
                weight=weight,disable=disable)
    return json.loads(subprocess.check_output(['node',str(Path(__file__).with_suffix('.cjs'))],
                                             input=json.dumps(args).encode()))


@unittest.skipUnless(shutil.which('node'), 'requires Node')
class TestTrace(unittest.TestCase):
    def test_path(self):
        blob, image = fixture()
        for k,weight,disable in [(0,4,-1),(1,8,48),(0,9,16),(0,19,32)]:
            result = check(blob,'c13',b64encode(image.tobytes()).decode(),1,k,weight,disable)
            self.assertGreater(result['calls'],1)
            self.assertGreater(result['edges'],100)
            self.assertLess(result['gap'],1e-10)

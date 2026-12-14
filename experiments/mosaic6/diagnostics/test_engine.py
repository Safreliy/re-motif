import json
import shutil
import subprocess
import unittest
from base64 import b64encode
from pathlib import Path
import numpy as np

from .codec import browser, decode
from .fixture import fixture
from .replay import forward, symmetric_slope


CHECK = """
const engine = require('./engine.js');
const {payload,rgb,task,cls,weight,disable,pixel} = JSON.parse(require('fs').readFileSync(0,'utf8'));
const m = engine.decode(payload), x = engine.normalize(rgb);
const f = engine.forward(m,task,x,disable);
const b = engine.backward(m,f,cls,0,weight);
const pick = e => Object.fromEntries(['x','a','u','p','v','q','out'].map(k=>[k,Array.from(e[k])]));
console.log(JSON.stringify({layers:f.layers.map(pick),z:Array.from(f.logits),
  slope:b.weight,pixel:b.rgb[pixel],refs:b.uses}));
"""


@unittest.skipUnless(shutil.which('node'), 'requires Node')
class EngineTests(unittest.TestCase):
    def test_multiple_paths(self):
        for mode,skip,t in (('silu',1.,None),('relu',0.,48),('gate',.25,16),
                            ('identity',1.,None),('silu_p',1.,None),('silu_q',1.,None),('silu',.8,48)):
            with self.subTest(inner=mode,skip=skip,bypass=t):
                blob,image = fixture(inner=mode,skip=skip,gain=.8)
                p = decode(blob)
                x = (image-127.5)/127.5
                data = dict(payload=browser(blob),task='c13',cls=2,weight=4,
                            rgb=b64encode(image.tobytes()).decode(),disable=t,pixel=2415)
                run = json.loads(subprocess.check_output(
                    ['node','-e',CHECK], cwd=Path(__file__).parent, input=json.dumps(data).encode()))
                z,layers = forward(p,'c13',x,t)
                np.testing.assert_allclose(z,run['z'],rtol=0,atol=2e-12)
                for ref,layer in zip(layers,run['layers']):
                    for key,v in ref.items():
                        np.testing.assert_allclose(v.ravel(),layer[key],rtol=0,atol=2e-12)
                self.assertGreater(len(run['refs']),1)
                self.assertAlmostEqual(sum(r['sum'] for r in run['refs']),run['slope'],places=14)
                weight = symmetric_slope(p,'c13',x,2,'bank',4,disable=t)
                pixel = symmetric_slope(p,'c13',x,2,'pixel',2415,disable=t)
                self.assertAlmostEqual(weight,run['slope'],places=8)
                self.assertAlmostEqual(pixel,run['pixel'],places=8)

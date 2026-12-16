import unittest
if __package__:
    from .inference import measure, speed_result, decode_variation, LABELS
else:
    from inference import measure, speed_result, decode_variation, LABELS


def fixture():
    def phase(ms,tokens):
        return dict(samples_ms=[ms-.5,ms+.5]*10,median_ms=ms,tokens_per_second=1000*tokens/ms,
                    baseline_allocated_bytes=10,peak_allocated_bytes=30,
                    peak_increment_bytes=20,peak_reserved_bytes=50)
    return dict(schema=1,batch=1,clock='cuda_events',gpu='NVIDIA GeForce RTX 5070 Ti',
                dtype='bfloat16',warmup=5,repeats=20,token_offset=0,packed=False,
                prompt_tokens=128,decode_tokens=32,config=dict(layers=6,d=256,seq=256),
                checkpoint_sha256='1'*64,tokens_sha256='2'*64,kv_allocated_bytes=983040,
                parity=dict(atol=.04,rtol=.05,prefill_max_abs_error=0,decode_max_abs_error=.0625),
                prefill=phase(2,128),decode=dict(phase(64,32),ms_per_step=2))


class Inference(unittest.TestCase):
    def test_measure(self):
        self.assertEqual(measure(fixture(),1,False),[64000,500])

    def test_bad_inputs(self):
        for key,value in [('batch',16),('warmup',4),('kv_allocated_bytes',0)]:
            with self.assertRaises(ValueError):
                measure(dict(fixture(),**{key:value}),1,False)
        row = fixture()
        row['decode']['samples_ms'].pop()
        with self.assertRaisesRegex(ValueError,'KV samples'):
            measure(row,1,False)

    def test_partial_precisions(self):
        import tempfile
        from pathlib import Path
        if __package__:
            from .inference import kv_section
        else:
            from inference import kv_section
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dtype,batch in [('bfloat16',1),('float32',16)]:
                (root/f'kv_hier_both_101_{dtype}_b{batch}_r0.rc').write_text('1')
            html = kv_section(root,{},None,lambda h,r:str(r))
            self.assertEqual(html.count('Проверено 0 из 64'),2)
            self.assertIn('BF16',html)
            self.assertIn('FP32',html)
            self.assertNotIn('Порог ③',html)

    def test_decode_variation(self):
        grid = {}
        for name in LABELS:
            times = (40,120) if name=='c_slow_packed' else (80,80) if name=='wide' else (60,120)
            for i,t in enumerate(times):
                grid[16,name,i] = ({'decode':{'samples_ms':[t-1,t+1]*10}},None)
        html = decode_variation(grid)
        self.assertIn('1 из 16',html)
        self.assertIn('40,000 и 120,000 мс',html)
        self.assertIn('2,000 и 0,667',html)
        self.assertIn('в другом — wide',html)

    def test_speed(self):
        self.assertEqual(speed_result([1.3,1.1],0,0),'нет')
        self.assertEqual(speed_result([1.4,1.1],0,0),'только в среднем')
        self.assertEqual(speed_result([1.3,1.3],3.001,4),'нет')
        self.assertEqual(speed_result([1.2,1.2],3,3.001),'оба, PPL по точке')
        self.assertEqual(speed_result([1.2,1.2],3,3),'оба обхода')

    def test_series(self):
        import json
        import tempfile
        from pathlib import Path
        if __package__:
            from .inference import LABELS, MODELS, MAIN, kv_section
            from .test_cohort import sample
            from .report import table
        else:
            from inference import LABELS, MODELS, MAIN, kv_section
            from test_cohort import sample
            from report import table
        data = {f'{m}_{s}':sample(m,s,.0015,3) for m in MODELS for s in MAIN}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = []
            for b in (1,16):
                for i in (0,1):
                    for label in (LABELS if i==0 else reversed(LABELS)):
                        key = f'kv_{label}_101_bfloat16_b{b}_r{i}'
                        run = label.removesuffix('_packed')
                        row = fixture()
                        row['config'].update(kind=run,seed=101)
                        row.update(batch=b,packed=label.endswith('_packed'),model_tensor_bytes=100,
                                   packed_max_abs_error=0,checkpoint=f'raw/{run}_101/last.pt')
                        row['kv_allocated_bytes'] *= b
                        for phase in ('prefill','decode'):
                            row[phase]['tokens_per_second'] *= b
                        (root/(key+'.json')).write_text(json.dumps(row))
                        events.append([len(events),'start',key])
            (root/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
            result = kv_section(root,data,None,table)
            self.assertIn('Порог ③ · пакет 16 · dev',result)
            self.assertNotIn('закрытый тест',result)
            events[0],events[1]=events[1],events[0]
            (root/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
            with self.assertRaisesRegex(ValueError,'KV order'):
                kv_section(root,data,None,table)

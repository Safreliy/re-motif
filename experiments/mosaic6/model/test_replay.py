"""CPU-only negative controls for independent replay checks. Run this file directly."""
import base64
import copy
import hashlib
import unittest
if __package__:
    from .audit import initial, replay
    from .check_probe import verify
else:
    from audit import initial, replay
    from check_probe import verify


def fixture():
    preds = bytes(500)
    changed = b'\x01'+preds[1:]
    rows,scores,classes = [],{},{}
    defs,roots = initial(3,96)
    for i in range(1,9):
        task = f'c{11+i}'
        name = f'm20s03/{i}'
        row = dict(name=name,parent=f'm20s03/{i-1}',mode='cum',phase='test',method='growth',
                   order=0,pos=i,k=20,seed=3,inner='silu',task=task,recipe=0,
                   parent_sha=str(i-1),pt_sha=str(i),npz_sha='hash',sites=96)
        if i==1:
            row.update(edit_kind='birth',edit_sites=1)
        else:
            row.update(inherited_sites=1,original=20.,fixed=20.,refit=19.8,
                       predictions=(preds+preds+changed).hex(),changes_fixed=0,changes_refit=1,
                       links=[dict(slot=16,lineage=[[48,'c12']],source=roots[16])])
            rows.append(row)
        scores[name]=dict(row,predictions={task:hashlib.sha256(preds).hexdigest()},accuracy=[20.])
        classes[name]=base64.b64encode(preds).decode('ascii')
    return rows,scores,classes


class TestReplay(unittest.TestCase):
    def test_codes(self):
        rows,scores,classes = fixture()
        result = verify(rows,scores,classes)[0]['total']
        self.assertEqual(result['changes_refit'],7)
        self.assertAlmostEqual(result['refit_pp'],.2)
        for mutation in (dict(fixed=0.),dict(inherited_sites=0),dict(pos=1),
                         dict(predictions='0000'),dict(changes_refit=0)):
            bad = copy.deepcopy(rows)
            bad[0].update(mutation)
            with self.assertRaises(ValueError):
                verify(bad,scores,classes)
        with self.assertRaises(ValueError):
            verify(rows[:-1],scores,classes)
        rows[0]['links'][0]['lineage'][0][1]='c19'
        with self.assertRaisesRegex(ValueError,'invalid birth task'):
            verify(rows,scores,classes)

    def test_duplicate(self):
        defs,roots = initial(3,96)
        positions = [j for j,t in enumerate(roots) if t==32]
        spec = dict(kind='Q',left=16,right=0,parent=32,born='c12')
        p = dict(parent=32,definition=spec,positions=positions,target=48)
        row = dict(name='demo',task='c12',choice=0,proposals=[p])
        info,archive,after = replay(row,defs,roots)
        self.assertEqual(len(archive),49)
        self.assertEqual(after.count(48),6)
        self.assertTrue(info['birth'])
        row['proposals'].append(copy.deepcopy(p))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            replay(row,defs,roots)


if __name__=='__main__':
    unittest.main()

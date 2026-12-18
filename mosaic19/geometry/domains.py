"""Energy and route coverage for the actual bank40 centers. Calibration only."""
import csv
import json
import math
import sys
from pathlib import Path


def table(root):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    all_docs = read('energy')
    assert all_docs['split']=='calibration'
    assert [d['id'] for d in all_docs['docs']]==list(range(200000,200017))+list(range(250000,250004))
    assert all(d['tokens']==256 for d in all_docs['docs'])
    net = read('network_full176')
    layers = net['configs']['bank40']
    pilot = read('teacher_all')
    domains = read('energy_domain') if (root/'energy_domain.json').exists() else {}
    if domains:
        expected = {int(d['id']):d['token_sha256'] for d in all_docs['docs']}
        for key,start in [('t4',200000),('t4extra',200004),('prose',250000)]:
            ids = list(map(int,domains[key]['docs']))
            assert sorted(ids)==list(range(start,start+4))
            hashes = domains[key]['token_sha256']
            if isinstance(hashes,dict):
                hashes = [hashes[str(i)] for i in ids]
            assert hashes==[expected[i] for i in ids], (key,'token mismatch')
    for layer in range(40):
        path = layers[str(layer)]
        bank = read('bank_'+Path(path).stem)
        assert net['sha256'][path]==bank['sha256']
        centers = set(bank['centers'])
        assert len(centers)==176 and min(centers)>=0 and max(centers)<256
        ref = next(r for r in pilot if r['layer']==layer and r['split']=='calibration')
        assert ref['sha256']==bank['inputs']['calibration']['sha256']
        def vectors(source):
            return source['counts'][layer],source['energy'][layer]
        def row(label,counts,energy,n):
            assert len(counts)==256 and sum(counts)==n*2048 and min(counts)>=0
            kept = sum(counts[i] for i in centers)
            result = dict(layer=layer,group=label,assignments=sum(counts),kept=kept,
                          coverage=kept/sum(counts),energy=None,energy_kept=None,energy_coverage=None)
            if energy is not None:
                assert len(energy)==256 and min(energy)>=-1e-6
                total = math.fsum(energy)
                used = math.fsum(energy[i] for i in centers)
                result.update(energy=total,energy_kept=used,energy_coverage=used/total)
            return result
        counts,energy = vectors(all_docs)
        yield row('all21',counts,energy,21)
        full = {0:'teacher_full',3:'teacher_full03',20:'teacher_full20'}.get(layer)
        technical = None
        if full:
            technical = next(r for r in read(full) if r['layer']==layer and r['split']=='calibration')['counts']
        if domains:
            for key in ('t4','t4extra','prose'):
                yield row(key,*vectors(domains[key]),4)
            assert vectors(domains['t4'])[0]==ref['counts']
            pc,pe = vectors(domains['prose'])
            tc = [a-b for a,b in zip(counts,pc)]
            te = [a-b for a,b in zip(energy,pe)]
            if technical is not None:
                assert tc==technical
            yield row('tech17',tc,te,17)
        elif technical is not None:
            yield row('tech17',technical,None,17)
            yield row('prose_subtracted',[a-b for a,b in zip(counts,technical)],None,4)


if __name__=='__main__':
    data = list(table(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)

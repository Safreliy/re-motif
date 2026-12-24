"""Build B's input inventory for C. Only C can publish the CPU test freeze."""
import argparse
import json
from .direct import check, plans
from .extension import ROOT, lock
from .ledger import read, require, SEEDS, CONTROLS


def inventory(root=ROOT, partial=False):
    winner=lock(root)['winner']
    jobs=plans(winner,root)
    expected={(k,s,16000) for s in SEEDS for k in
              ('abc',*CONTROLS,'ab','ab_aligned','wide','abc_unaligned','abc_residual')}
    expected.update((k,s,16000) for k in ('abc',winner) for s in (28,29))
    expected.update((k,s,n) for _,k,s,n,_ in jobs.values())
    require(len(expected)==41,'unexpected test panel')
    main,extra,short,pairs=[],[],[],[]
    hashes={}
    for folder in ('main','secondary','extension','time','ideal'):
        series='central' if folder in ('main','secondary') else folder
        for path in sorted((root/folder).glob('*/*.jsonl')):
            r=read(path,series=series)
            k,s,n=r['id'],r['seed'],r['curve'][-1]['step']
            job=path.parent.name
            require((k,s,n) in expected and job not in hashes,'extra or duplicate run')
            expected.remove((k,s,n))
            hashes[job]=dict(log_sha256=r['log_sha'],weight_sha256=r['weights'])
            item=dict(job_id=job,candidate=k,seed=s,log=path.relative_to(root.parent.parent).as_posix())
            if series in ('time','ideal'):
                check(job,r,jobs)
                anchor=jobs[job][-1]
                control='dense' if job.startswith('main-') else winner
                short.append(dict(item,steps=n))
                pairs.append(dict(control=control,seed=s,metric='train_seconds' if series=='time' else 'ideal',
                                  abc_job_id=job if k=='abc' else anchor,
                                  control_job_id=anchor if k=='abc' else job,
                                  plan=f'mosaic26/b/plans/{control}25.json'))
            elif series=='extension':
                extra.append(item)
            else:
                main.append(item)
    for field in ('log_sha256','weight_sha256'):
        require(len({x[field] for x in hashes.values()})==len(hashes),'duplicate '+field)
    anchors={p['job_id'] for p in main}
    require(len(pairs)==4 and all(j[-1] in anchors for j in jobs.values()),'direct anchors')
    require(partial or not expected,'pending runs: '+str(sorted(expected)))
    return dict(complete=not expected,missing=sorted(expected),sha256_by_job=hashes,
                registry_fragment=dict(runs=main,extension=dict(runs=extra),
                direct=dict(runs=short,pairs=pairs),artifacts=dict(
                primary_selection='mosaic26/b/selected-25-27.json',
                training_protocol='mosaic26/b/PROTOCOL.md',training_code='mosaic26/b/frozen.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    print(json.dumps(inventory(partial=parser.parse_args().partial),indent=2))

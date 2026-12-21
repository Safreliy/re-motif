"""E-02 paired pilot accounting. The common unit is a family, not a layer."""
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import math
from replay_e02 import audit, ARMS
from check_s import require, sha
from e02 import DOMAINS, LAYERS, interval

CONTRASTS = (('shared','q4_0_layer'), ('shared','mixed_equal'),
             ('shared','private'), ('pruned','q4_0_layer'))


def contrasts(families, by_layer):
    require(all([r['id'] for r in cases] == [f['id'] for f in families] for cases in by_layer), 'family order')
    result = {}
    for a,b in CONTRASTS:
        differences = [[r['nll'][a]-r['nll'][b] for r in rows] for rows in zip(*by_layer,strict=True)]
        result[a+'_minus_'+b] = interval(families,differences)
    return result


def describe(rows):
    # Mean of per-family fractions. A zero denominator has no defined recovery.
    fractions = {}
    for arm in ('shared','private','mixed_equal','pruned'):
        recovered = [1-row['nmse'][arm]/row['nmse']['q4_0_layer'] for row in rows
                     if row['nmse']['q4_0_layer'] > 0]
        fractions[arm] = dict(n=len(recovered), mean=mean(recovered) if recovered else None)
    return dict(nll={a:mean(row['nll'][a] for row in rows) for a in ARMS},
                local_nmse_recovered=fractions,
                mac_total={key:sum(row['mac'][key] for row in rows) for key in rows[0]['mac']})


def check_pilot(root, sources, sizing):
    report = json.loads(sizing.read_bytes())
    require(sha(sizing.read_bytes())=='5cfe1f7714e1652924dd049758584941d01ca57e7c0a9d150a052831b55c2171','sizing')
    families = [dict(id=f'V{i+1:02d}',domain=d) for i,d in enumerate(DOMAINS)]
    evidence, guards, panel = {}, [], []
    for layer in LAYERS:
        base = root/f'E-02-L{layer}-open-pilot'
        actual = audit(base,sources,'pilot')
        rows = actual['cases']
        panel.append(rows)
        expected = report['pilot_evidence_by_layer'][str(layer)]
        require(sha((base/'pilot/worker.json').read_bytes())==expected['pilot_worker_sha256'],'startup binding')
        for k in ('terminal_sha256','profile_sha256','preparation_sha256'):
            require(actual[k]==expected[k],k)
        require([r['case_sha256'] for r in rows]==expected['pilot_case_sha256'],'case list')
        guard = actual['guard_estimate_s']
        require(guard==expected['guarded_case_s']<=180,'wall')
        require(actual['startup_s']*1.25==expected['startup_with_margin_s']<=300,'startup')
        guards.append(guard)
        evidence[layer] = dict(**describe(rows), contrasts=contrasts(families,[rows]),
                               terminal_sha256=actual['terminal_sha256'], guard_s=guard,
                               startup_with_margin_s=1.25*actual['startup_s'])
    require(all(len({r['nll']['dp6'] for r in trio})==1 for trio in zip(*panel,strict=True)),'frozen DP6')
    combined = contrasts(families,panel)
    for a,b in CONTRASTS:
        key = a+'_minus_'+b
        candidate = report['precision_nat_per_token']['three_layer_equal_weight'][key]
        differences = [mean(r['nll'][a]-r['nll'][b] for r in rr) for rr in zip(*panel,strict=True)]
        require(math.isclose(combined[key]['mean'],candidate['pilot_mean'],abs_tol=1e-12),'paired NLL')
        mde = (1.959963984540054 + .8416212335729143)*stdev(differences)/math.sqrt(18)
        require(math.isclose(candidate['mde_at_80_percent']['18']['pooled_sd'],mde,abs_tol=1e-12),'precision')
    for count, item in zip((9,12,15,18),report['candidates'],strict=True):
        eta = 3*(300+180)+(count-1)*sum(guards)+300+max(guards)
        require(item['families']==count and math.isclose(eta,item['eta_s']) and eta<=report['available_s'],'ETA')
    require(report['available_s']==7200 and report['selected_closed_balanced_prefix_count']==18,'size')
    return dict(scope='V01-V03 only, one per stratum. Three separate single-layer interventions.',
                layers=evidence, joint_contrasts=combined, planned_18_eta_s=eta)


if __name__=='__main__':
    print(json.dumps(check_pilot(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

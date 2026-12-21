"""Independent serialized-size census and prespecified family estimator for E-02."""
import hashlib
import json
import numpy as np
from check_s import require

DOMAINS = ('technical', 'code', 'prose')
LAYERS = (0, 20, 39)
SEED = 220224
HIDDEN = 2048
INNER = 512
ROUTES = 8
CHANNELS = 30
SLOTS = 8
EXPERTS = 256
MATRICES = 3 * EXPERTS
BLOCKS = INNER * HIDDEN // 32
Q4_BYTES = MATRICES * BLOCKS * 18
BANK = CHANNELS * HIDDEN * 3 * 4
MAP = EXPERTS * SLOTS * (2 + 4 + 1)
PROMOTED, REM = divmod(BANK + MAP, 4)
REPAIRS = (('gate', CHANNELS, HIDDEN, 4), ('up', CHANNELS, HIDDEN, 4),
           ('down', CHANNELS, HIDDEN, 4), ('links', EXPERTS, SLOTS, 2),
           ('coef', EXPERTS, SLOTS, 4), ('mask', EXPERTS, SLOTS, 1))


def integer(i, width=4):
    return int(i).to_bytes(width, 'little')


def census(layer, arm):
    """Build the metadata independently, with direct byte offsets, no worker imports."""
    require(layer in LAYERS and arm in ('q4_0','mixed_equal','q4_0_repair'), 'scope')
    require(REM == 0, 'unrepresentable')
    header = 40 + MATRICES * 36 + len(REPAIRS) * 48
    padding = (-header) % 64
    begin = header + padding
    extra = BANK + MAP if arm == 'q4_0_repair' else 0
    q5 = PROMOTED if arm == 'mixed_equal' else 0
    payload = Q4_BYTES + 4*q5
    total = begin + payload + extra
    require(total % 64 == 0, 'unexpected tail')
    buf = bytearray(b'M22-E02\0' + integer(1) + integer(layer) + integer(MATRICES)
                    + integer(len(REPAIRS)) + integer(begin,8) + integer(total,8))
    offset = begin
    for i in range(MATRICES):
        expert, role = divmod(i, 3)
        rows, cols = (HIDDEN, INNER) if role == 2 else (INNER, HIDDEN)
        k = (i+1)*q5//MATRICES - i*q5//MATRICES
        length = 18*BLOCKS + 4*k
        buf.extend(integer(expert,2) + integer(role,2) + integer(rows) + integer(cols)
                   + integer(offset,8) + integer(length,8) + integer(k>0) + integer(k))
        offset += length
    for name, rows, cols, size in REPAIRS:
        count = size*rows*cols if extra else 0
        buf.extend(name.encode().ljust(16,b'\0') + integer(rows) + integer(cols)
                   + integer(0) + integer(size) + integer(offset,8) + integer(count,8))
        offset += count
    require(len(buf) == header and offset == total, 'descriptor census')
    return dict(layer_bytes=total, quant_payload_bytes=payload, repair_payload_bytes=extra,
                descriptor_and_header_bytes=header, header_alignment_bytes=padding, tail_alignment_bytes=0,
                metadata_sha256=hashlib.sha256(buf+bytes(padding)).hexdigest(),
                q5_promoted_blocks=q5, descriptor_count=MATRICES)


def check_layout(prep):
    layer = prep['layer']
    require(prep['encoded_experts']==EXPERTS, 'incomplete layer')
    for arm in ('q4_0','q4_0_repair','mixed_equal'):
        require(prep['serialization'][arm] == census(layer,arm), 'serialization '+arm)
    require(prep['mixed_bytes_observed']==Q4_BYTES+BANK+MAP and
            prep['q4_bytes_observed']==Q4_BYTES, 'observed payload')


def mac(coverage, tokens):
    n = tokens*ROUTES
    shared = coverage['shared']['hits']
    private = coverage['private']['hits']
    require(0<=private<=shared<=n, 'repair routes')
    # Both arms execute the entire dense projection before masks.
    return {'executed_per_arm': n*SLOTS*3*HIDDEN, 'shared_useful': shared*SLOTS*3*HIDDEN,
            'private_useful': private*3*HIDDEN, 'q4_base': n*INNER*3*HIDDEN}


def interval(families, deltas):
    """Rows are paired sources. Columns represent one layer, or all three in order."""
    n = len(families)
    require(n in (3,9,12,15,18), 'unexpected size')
    require(len(set(f['id'] for f in families))==n, 'duplicate family')
    require([f['domain'] for f in families]==list(DOMAINS)*(n//3), 'imbalanced set')
    values = np.asarray(deltas, dtype=np.float64)
    require(values.shape in ((n,1),(n,3)) and np.isfinite(values).all(), 'incomplete pairs')
    per_source = values.mean(axis=1)
    result = dict(mean=float(per_source.mean()), families=n, ci95=None)
    # The open pilot has one source per domain. A stratified resample is constant.
    if n==3:
        return result
    draws = np.random.default_rng(SEED).integers(n//3, size=(10000, 3, n//3))
    rows = 3*draws + np.arange(3)[None,:,None]
    sampled = per_source[rows].mean(axis=(1,2))
    result['ci95'] = np.quantile(sampled,[.025,.975],method='linear').tolist()
    return result


if __name__ == '__main__':
    print(json.dumps({layer:{a:census(layer,a) for a in ('q4_0','q4_0_repair','mixed_equal')}
                      for layer in LAYERS}, indent=2))

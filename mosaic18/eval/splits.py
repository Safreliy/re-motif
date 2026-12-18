"""Check exact BPE document overlap without opening sealed data."""
import hashlib
import json
import struct
import sys
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(root, pins):
    verified = {}
    def read(file):
        if file.startswith('sealed'):
            raise ValueError('sealed input prohibited during selection')
        raw = (root / file).read_bytes()
        if sha(raw) != pins['files'][file]:
            raise ValueError(file)
        verified[file] = pins["files"][file]
        return raw

    def docs(split):
        idx = [i for i, in struct.iter_unpack('<q', read(split+'.idx'))]
        data = memoryview(read(split+'.bin'))
        if idx[0] or idx[-1]*2 != len(data):
            raise ValueError(split)
        result = []
        for a, z in zip(idx, idx[1:]):
            if z <= a+1 or data[a*2:a*2+2] != b'\0\0':
                raise ValueError((split, a))
            result.append(sha(data[a*2+2:z*2]))
        return result

    read('tokenizer.json')
    ext = json.loads(read('extension.json'))
    train, dev = docs('train'), docs('dev')
    if train[7762:] != [d['bpe'] for d in ext['docs']]:
        raise ValueError('extension order')
    sets = dict(train=train, dev=dev, sealed=pins['sealed'])
    counts = {k:len(v) for k,v in sets.items()}
    overlap = {a+'_'+b:len(set(x)&set(y)) for a,x in sets.items()
               for b,y in sets.items() if a < b}
    if any(overlap.values()) or counts != dict(train=14465, dev=60, sealed=128):
        raise ValueError((counts, overlap))
    if len(set(sets['sealed'])) != 128:
        raise ValueError('duplicate sealed documents')
    return dict(documents=counts, overlap=overlap, files_verified=verified,
                ordered_document_hashes={k:sha(bytes.fromhex(''.join(v))) for k,v in sets.items()},
                distinct={k:len(set(v)) for k,v in sets.items()},
                sealed_source='XVI/XVII archive pins only, reused holdout')


if __name__ == '__main__':
    pins = json.loads(Path(__file__).with_name('pins.json').read_bytes())
    print(json.dumps(check(Path(sys.argv[1]), pins)))

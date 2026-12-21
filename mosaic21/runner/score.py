"""Score frozen XXI tasks without executing generated Python."""

import argparse
import ast
from collections import Counter
import json
import math
from pathlib import Path
import sys
import re
import sqlite3
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import atomic_row, jsonl, on_root, read_checked, sha


DOMAINS = ('sql', 'python', 'documents')
MAX_ANSWER_BYTES = 16_384
FENCES = re.compile(r'^\x60{3}(sql|python|text)?[ \t]*\r?\n(.*?)\r?\n\x60{3}$', re.IGNORECASE | re.DOTALL)
MAX_SQL_ROWS = 512
FUNCTIONS = set('abs avg coalesce count dense_rank glob group_concat ifnull instr lag lead length like '
                'lower ltrim max min nullif rank replace round row_number rtrim substr sum total trim '
                'typeof upper date strftime printf'.split())


def unwrap(text, language):
    if len(text.encode('utf-8')) > MAX_ANSWER_BYTES:
        raise ValueError('answer exceeds byte limit')
    text = text.strip()
    match = FENCES.fullmatch(text)
    if match is not None and (match[1] or language).lower() == language:
        return match[2].strip()
    return text


def normalize(text, rule):
    normalized = unicodedata.normalize('NFC', text.strip())
    if rule == 'exact':
        return normalized
    if rule == 'casefold':
        return normalized.casefold()
    raise ValueError(f'unknown normalization: {rule}')


def literal(text):
    tree = ast.parse(text, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 1024:
        raise ValueError('literal exceeds node limit')
    return ast.literal_eval(tree)


def python_value(value):
    kind = type(value)
    if kind in (list, tuple):
        return kind.__name__, tuple(map(python_value, value))
    if kind in (set, frozenset):
        return kind.__name__, frozenset(map(python_value, value))
    if kind is dict:
        return 'dict', frozenset((python_value(k), python_value(v)) for k, v in value.items())
    if kind in (int, float, str, bool, bytes, complex) or value is None:
        return kind.__name__, value
    raise ValueError('unsupported result type')


def sql_value(value):
    if isinstance(value, (float, int)):
        if not math.isfinite(value):
            raise ValueError('nonfinite SQLite value')
        return 'number', value
    if value is None or isinstance(value, (str, bytes)):
        return type(value).__name__, value
    raise ValueError('unknown SQLite result type')


def sql_rows(fixture, query, tables):
    db = sqlite3.connect(fixture.as_uri() + '?mode=ro&immutable=1', uri=True, timeout=0)
    try:
        db.enable_load_extension(False)
        db.execute('PRAGMA trusted_schema = OFF')
        db.execute('PRAGMA query_only = ON')
        db.execute('PRAGMA temp_store = MEMORY')
        for category, limit in (
            (sqlite3.SQLITE_LIMIT_LENGTH, 131_072),
            (sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_ANSWER_BYTES),
            (sqlite3.SQLITE_LIMIT_COLUMN, 64),
            (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 64),
            (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 16),
            (sqlite3.SQLITE_LIMIT_VDBE_OP, 25_000),
            (sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 0),
            (sqlite3.SQLITE_LIMIT_ATTACHED, 0),
        ):
            db.setlimit(category, limit)

        def authorizer(action, first, second, database, source):
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and database == 'main' and first in tables:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (second or '').lower() in FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        max_steps = 300
        deadline = time.monotonic() + 0.30

        def progress():
            nonlocal max_steps
            max_steps -= 1
            return int(max_steps <= 0 or time.monotonic() > deadline)

        db.set_authorizer(authorizer)
        db.set_progress_handler(progress, 500)
        rows = db.execute(query).fetchmany(MAX_SQL_ROWS + 1)
        if len(rows) > MAX_SQL_ROWS:
            raise ValueError('too many SQLite output rows')
        return [tuple(map(sql_value, row)) for row in rows]
    finally:
        db.close()


def sql_equal(answer, reference, fixtures):
    compare = tuple if reference['ordered'] else Counter
    for fixture in fixtures:
        wanted = sql_rows(fixture, reference['query'], reference['tables'])
        actual = sql_rows(fixture, answer, reference['tables'])
        if compare(actual) != compare(wanted):
            return False
    return True


def score(task, raw, fixture_dir):
    if raw['status'] != 'ok' or raw.get('stop') in ('timeout', 'error'):
        return 0, 'generation_failure'
    kind = task['domain']
    reference = task['reference']
    try:
        text = unwrap(raw['text'], {'sql': 'sql', 'python': 'python', 'documents': 'text'}[kind])
        if not text:
            return 0, 'empty'
        if kind == 'documents':
            actual = normalize(text, reference['normalization'])
            correct = actual in {normalize(x, reference['normalization']) for x in reference['accepted']}
        elif kind == 'python':
            correct = python_value(literal(text)) == python_value(literal(reference['literal']))
        else:
            fixtures = [on_root(fixture_dir, name) for name in reference['fixtures']]
            correct = sql_equal(text, reference, fixtures)
    except (ValueError, SyntaxError, TypeError, RecursionError, sqlite3.Error):
        return 0, 'invalid_answer'
    return int(correct), 'correct' if correct else 'different_answer'


def verify_reference(task, fixture_dir):
    if task['domain'] == 'sql':
        ref = task['reference']
        if not ref['fixtures'] or not ref['tables']:
            raise ValueError(f"missing SQL fixture or table: {task['id']}")
        for filename in ref['fixtures']:
            sql_rows(on_root(fixture_dir, filename), ref['query'], ref['tables'])
    elif task['domain'] == 'python':
        python_value(literal(task['reference']['literal']))
    elif task['domain'] == 'documents':
        ref = task['reference']
        if not ref['accepted'] or not all(normalize(value, ref['normalization']) for value in ref['accepted']):
            raise ValueError(f"empty document reference: {task['id']}")
    else:
        raise ValueError(f"bad task domain: {task['id']}")


def main(args):
    manifest = json.loads(read_checked(args.manifest, args.manifest_sha))
    if sha(Path(__file__)) != manifest['scorer_sha256']:
        raise ValueError('scorer version differs from manifest')
    if args.arm not in manifest['arms']:
        raise ValueError('model arm differs from manifest')
    tasks = jsonl(read_checked(args.references, manifest['reference_sha256']))
    if [row['id'] for row in tasks] != manifest['task_ids']:
        raise ValueError('task ID/order mismatch')
    fixtures = args.fixtures.resolve()
    for path, digest in manifest['fixtures_sha256'].items():
        if sha(on_root(fixtures, path)) != digest:
            raise ValueError(f'fixture SHA mismatch: {path}')
    index = dict(zip(manifest['task_ids'], manifest['token_sha256s'], strict=True))
    for task in tasks:
        verify_reference(task, fixtures)
    identity = json.loads((args.generation / 'identity.json').read_bytes())
    if identity['arm'] != args.arm or identity['manifest'] != args.manifest_sha:
        raise ValueError('generation manifest/arm mismatch')
    rows, missing = [], []
    for position, task in enumerate(tasks):
        path = args.generation / f'task-{position:05}.json'
        if not path.is_file():
            missing.append(task['id'])
            continue
        raw = json.loads(path.read_bytes())
        if raw['id'] != task['id'] or raw['arm'] != args.arm or raw['token_sha256'] != index[task['id']]:
            raise ValueError(f'raw outcome binding mismatch: {path}')
        correct, reason = score(task, raw, fixtures)
        rows.append(dict(id=task['id'], domain=task['domain'], source=task['source'], arm=args.arm,
                         token_sha256=index[task['id']], raw_sha256=sha(path), correct=correct, reason=reason))
    atomic_row(args.output, dict(arm=args.arm, manifest_sha256=args.manifest_sha, expected=len(tasks),
                                 missing=missing, rows=rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', required=True, type=Path)
    cli.add_argument('--manifest-sha', required=True)
    cli.add_argument('--references', required=True, type=Path)
    cli.add_argument('--fixtures', required=True, type=Path)
    cli.add_argument('--generation', required=True, type=Path)
    cli.add_argument('--arm', required=True)
    cli.add_argument('--output', type=Path, required=True)
    main(cli.parse_args())

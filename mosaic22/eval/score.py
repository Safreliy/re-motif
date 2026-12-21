"""Offline evaluation. Model text is never run as Python."""
import re
import sqlite3
from contextlib import closing

ALLOWED = frozenset('abs avg ceil ceiling char coalesce count dense_rank floor glob group_concat hex ifnull iif instr lag lead length like lower ltrim max min mod nullif rank replace round row_number rtrim sign substr substring sum total trim typeof unicode upper'.split())

def execute(path, tables, sql):
    if not re.match(r'(?is)^select\b', sql) or len(sql.encode()) > 4096 or '\0' in sql:
        raise ValueError('single SELECT required')
    tables = set(tables)
    def authorize(op, a, b, db, trigger):
        if not trigger:
            if op == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if op == sqlite3.SQLITE_READ and a in tables and db in ('main',None):
                return sqlite3.SQLITE_OK
            if op == sqlite3.SQLITE_FUNCTION and b in ALLOWED:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro&immutable=1',
                                 uri=True,timeout=0,cached_statements=0)) as conn:
        conn.execute('PRAGMA trusted_schema=OFF')
        conn.execute('PRAGMA query_only=ON')
        conn.execute('PRAGMA temp_store=MEMORY')
        for name, n in dict(LENGTH=32768, SQL_LENGTH=4096, EXPR_DEPTH=32, COLUMN=32,
                            ATTACHED=0, VARIABLE_NUMBER=0, COMPOUND_SELECT=4,
                            VDBE_OP=4096, LIKE_PATTERN_LENGTH=128).items():
            conn.setlimit(getattr(sqlite3,'SQLITE_LIMIT_'+name),n)
        conn.set_authorizer(authorize)
        steps = iter(range(500))
        conn.set_progress_handler(lambda: int(next(steps,None) is None),100)
        c = conn.execute(sql)
        rows = c.fetchmany(65)
        if len(rows)>64:
            raise ValueError('too many rows')
        return [list(r) for r in rows]

def extract(text):
    lines = text.strip().splitlines()
    if lines and lines[0].strip().lower() in ('```','```sql','```sqlite','```python','```text'):
        lines = lines[1:]
        for i,line in enumerate(lines):
            if line.strip()=='```':
                lines=lines[:i]
                break
    return next((s.strip() for s in lines if s.strip()),'')

def grade(ref, text, base):
    def score(value):
        if not value:
            return False,False
        if ref['domain']=='sql':
            try:
                got=[execute(base/db,ref['tables'],value) for db in ref['fixtures']]
            except (sqlite3.Error,ValueError,MemoryError,OverflowError):
                return False,False
            return True,got==ref['expected']
        ok=bool(re.fullmatch(r'-?(0|[1-9][0-9]*)' if ref['domain']=='python' else r'\S+',value))
        return ok,value==ref['expected']
    fmt,strict=score(text.strip())
    _,content=score(extract(text))
    return dict(format=fmt,strict=strict,extracted=content)

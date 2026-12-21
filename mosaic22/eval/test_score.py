import sqlite3, unittest, tempfile
from pathlib import Path
from score import execute,grade

class Tests(unittest.TestCase):
    def test_sql(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'test.sqlite'
            c=sqlite3.connect(db)
            c.executescript('CREATE TABLE t(x INT); INSERT INTO t VALUES(3),(2),(1),(0);')
            c.close()
            before=db.read_bytes()
            for s in ['delete from t','select * from sqlite_master','select load_extension(1)',
                      'select * from pragma_table_info("t")','select 1; select 2',
                      'select randomblob(1)','select printf("%1000000s",1)',
                      'select count(*) from t,t,t,t,t,t,t,t,t,t,t']:
                with self.subTest(s=s),self.assertRaises((ValueError,sqlite3.Error,MemoryError)):
                    execute(db,['t'],s)
            self.assertEqual([[4]],execute(db,['t'],'select count(*) from t;'))
            self.assertEqual(before,db.read_bytes())
    def test_text(self):
        ref=dict(domain='python',expected='3')
        self.assertEqual(grade(ref,'3\nmore',None),dict(format=False,strict=False,extracted=True))
        self.assertFalse(grade(ref,'print(3)',None)['extracted'])
        self.assertTrue(grade(ref,' 3\n',None)['strict'])

if __name__=='__main__':
    unittest.main()

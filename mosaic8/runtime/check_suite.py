"""Discover explicitly named modules including tests under namespace packages."""
from pathlib import Path
import sys
import os
import unittest


def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
    os.chdir(root)
    sys.path.insert(0,str(root))
    names=['.'.join(p.with_suffix('').parts) for p in sorted(Path('mosaic8').glob('*/test_*.py'))]
    if not names: raise RuntimeError('No tests discovered')
    print('Running',names)
    suite=unittest.defaultTestLoader.loadTestsFromNames(names)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    return int(not result.wasSuccessful())

if __name__=='__main__':
    sys.exit(main())

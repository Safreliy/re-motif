"""Run an installed project module on immutable prefixes of partial shards."""
import sys,runpy
from .early import Store,get
Store.get=get
sys.argv=sys.argv[1:]
runpy.run_module(sys.argv[0],run_name="__main__",alter_sys=True)

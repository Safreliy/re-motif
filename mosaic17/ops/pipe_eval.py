"""Launch evaluation under the worker's Job Object with a local byte pipe."""
import ctypes as ct
import os
from pathlib import Path
import runpy
import sys
import threading


def main():
    import msvcrt
    if sys.argv[1] not in ("dev", "sealed", "smoke"):
        raise ValueError("Invalid pipe stage")
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.CreateNamedPipeW.restype = ct.c_void_p
    # Inbound only, first instance, no remote pipe clients.
    name = r"\\.\pipe\MosaicXVII_" + sys.argv[1]
    handle = ct.c_void_p(k.CreateNamedPipeW(name, 0x80001, 8, 1, 0, 1048576, 5000, None))
    if handle.value == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    timeout = threading.Timer(75, os._exit, args=(78,))
    timeout.daemon = True
    timeout.start()
    print("waiting", name, flush=True)
    if not k.ConnectNamedPipe(handle, None) and ct.get_last_error() != 535:
        raise ct.WinError(ct.get_last_error())
    timeout.cancel()
    fd = msvcrt.open_osfhandle(handle.value, os.O_RDONLY | os.O_BINARY)
    sys.stdin = os.fdopen(fd, "r", encoding="utf-8")
    if sys.argv[1] == "smoke" and len(sys.argv) == 2:
        import hashlib
        print(hashlib.sha256(sys.stdin.buffer.read(128)).hexdigest())
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    runpy.run_module("eval.final", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()

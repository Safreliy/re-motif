import sys, threading, os, time, shutil, datetime, runpy

deadline = datetime.datetime.fromisoformat("2026-12-16T10:27:00+00:00").timestamp()
os.environ["MOSAIC_STOP"] = str(deadline)
print("watch13", os.getpid(), "UTC", datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "deadline", datetime.datetime.fromtimestamp(deadline, datetime.timezone.utc).isoformat(),
      flush=True)


def guard():
    while time.time() < deadline:
        if shutil.disk_usage(".").free < 6 * 1024**3 or shutil.disk_usage("C:/").free < 11 * 1024**3:
            os._exit(75)
        time.sleep(1)
    os._exit(124)

threading.Thread(target=guard, daemon=True).start()
sys.argv.pop(0)
runpy.run_module(sys.argv[0], run_name="__main__")

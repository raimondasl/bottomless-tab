"""Toy child for checking jobrun.py: known allocations.

Parent: 300 MiB touched (bytearray, zero-filled, so in the working set) + 200 MiB committed but never touched
(VirtualAlloc MEM_COMMIT: commit charge, no working set). Holds them for 3 s, during which it starts a grandchild
(this interpreter) that touches 100 MiB and holds it 2 s. Expected: peak process commit = parent base + 500 MiB; peak
job commit = uv + parent base + 500 + grandchild base + 100 MiB; sampled peak WS sum = uv + bases + 300 + 100 MiB.
"""
import ctypes
import subprocess
import sys
import time

MiB = 1024 * 1024
if len(sys.argv) > 1 and sys.argv[1] == "grandchild":
    g = bytearray(100 * MiB)
    time.sleep(2.0)
    sys.exit(0)

k32 = ctypes.WinDLL("kernel32")
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32)
time.sleep(1.0)  # base reading
a = bytearray(300 * MiB)
p = k32.VirtualAlloc(None, 200 * MiB, 0x1000 | 0x2000, 0x04)
assert p
gc = subprocess.Popen([sys.executable, __file__, "grandchild"])
time.sleep(3.0)
gc.wait()
del a
time.sleep(1.0)

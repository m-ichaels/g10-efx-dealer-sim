"""The desk simulator's event loops: the C++ build (cpp/, imported as g10desk.g10core) when it is there, else the numba
loops of g10desk.sim and g10desk.sim2. `run` (sim.run, 12 results) and `run2` (sim2.run2, 14 results: the 12, then the final
price displacement and the book-walking cost) take the same arguments and return the same items as their numba originals.

BACKEND says where `run` comes from ("cpp" or "numba") and BACKEND2 where `run2` comes from: they differ only when
g10desk.g10core is an older build that has `run` but not `run2` (rebuild it with cpp/build.ps1). numba is imported only
for what the extension does not provide.
"""
import sys

try:
    from g10desk.g10core import run
    BACKEND = "cpp"
    _cpp_run2 = getattr(sys.modules["g10desk.g10core"], "run2", None)
except ImportError:
    from g10desk.sim import run
    BACKEND = "numba"
    _cpp_run2 = None

if _cpp_run2 is not None:
    run2 = _cpp_run2
    BACKEND2 = "cpp"
else:
    from g10desk.sim2 import run2
    BACKEND2 = "numba"

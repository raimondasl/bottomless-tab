import os
import sys
from pathlib import Path

import pytest
from threadpoolctl import threadpool_limits

from bottomless.generator import generate
from bottomless.seeds import PUBLIC_TEST_KEY
from helpers import GENERATED

# The machine the tests see (harness/machines.py): every test process declares the N100 before any harness module is
# imported (nothing above imports one), so harness.slots.N_SLOTS is 3 wherever the suite runs (on the N100 its
# profile's 3; on the 285H, whose hardware is not the N100's, the fail-safe 3) and nothing depends on a
# private/machine_id. The runner's machine check sees each test's stand-in host instead (loop_fakes.roots, Roots.host).
os.environ["BLL_MACHINE"] = "n100"

# On Windows, tmp_path folders live in the home folder (~\.bll-pytest), not under %TEMP%. On the 285H some program
# briefly opens folders newly made under %TEMP% (within about 2 ms of their parent being renamed into place), and
# Windows refuses to rename a folder while anything inside it is open: the red-team tests' CV work-folder rename,
# right after begin's, then failed now and then with WinError 5 (harness/evaluator.py _new_folder). It was never seen
# outside %TEMP% (2026-10-11). The home folder keeps tmp_path under home, as the scrub tests need (home -> ~), and
# unlike %LOCALAPPDATA% the Claude desktop app does not redirect it, so Docker sees the folders the slow test mounts.
# pytest reads the root lazily (_pytest/tmpdir.py, getbasetemp), so setting it here is in time; an explicit
# PYTEST_DEBUG_TEMPROOT wins, and pytest keeps its default if the folder cannot be made.
if sys.platform == "win32" and not os.environ.get("PYTEST_DEBUG_TEMPROOT"):
    _temproot = Path.home() / ".bll-pytest"
    try:
        _temproot.mkdir(exist_ok=True)
    except OSError:
        pass
    else:
        os.environ["PYTEST_DEBUG_TEMPROOT"] = str(_temproot)


@pytest.fixture(autouse=True, scope="session")
def _single_thread():
    """Keep test runs light: this machine is shared."""
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="session")
def generated():
    return {name: generate(PUBLIC_TEST_KEY, f"test-{name}", cfg) for name, cfg in GENERATED.items()}


@pytest.fixture(scope="session")
def loop_data(tmp_path_factory):
    """One generated instance with a small private set and exact P (loop-harness tests; about 15 s, once)."""
    from loop_fakes import make_data

    data = make_data()
    data.folder = data.save(tmp_path_factory.mktemp("loop_data"))
    return data

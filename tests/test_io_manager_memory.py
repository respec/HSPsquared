"""IOManager keeps in memory only the result columns that it cannot read back (#241).

A result written at the step of the run keeps in memory only the columns that
are not saved to the time series target; read_ts reads the saved ones back.
The data frame that read_ts returns must be the same as the one written.
"""

# Standard library imports
import shutil
from pathlib import Path

# Third party imports
import numpy as np
import pandas as pd
import pytest

# First party imports
from hsp2.hsp2.main import main
from hsp2.hsp2io.io import IOManager
from hsp2.hsp2io.protocols import Category
from hsp2.hsp2tools.commands import import_uci

UCI = Path(__file__).parent / "test10" / "HSPFresults" / "test10.uci"
KEY = (Category.RESULTS, "PERLND", "P999", "TEST")


@pytest.fixture(scope="module")
def imported_test10(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("imported") / "test10.h5"
    import_uci(str(UCI.resolve()), str(path))
    return path


def _copy(imported: Path, tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    shutil.copy(imported, path)
    return path


def _frame() -> pd.DataFrame:
    index = pd.date_range("1976-01-01", periods=48, freq="h")
    values = np.random.default_rng(1).random((48, 3)).astype(np.float32)
    return pd.DataFrame(values, index=index, columns=["A", "B", "C"])


def _read(io_manager: IOManager) -> pd.DataFrame:
    return io_manager.read_ts(*KEY)


def _write(io_manager: IOManager, save_columns, outstep=2) -> pd.DataFrame:
    frame = _frame()
    io_manager.write_ts(
        frame.copy(), save_columns, *KEY, outstep=outstep, compress=False
    )
    return frame


def test_saved_columns_are_read_back(imported_test10, tmp_path):
    io_manager = IOManager(_copy(imported_test10, tmp_path, "a.h5"))
    frame = _write(io_manager, ["A", "C"])
    assert list(io_manager._in_memory[KEY].columns) == ["B"]
    pd.testing.assert_frame_equal(_read(io_manager), frame)
    # a second read of the same result
    pd.testing.assert_frame_equal(_read(io_manager), frame)


def test_result_with_all_columns_saved_is_not_kept(imported_test10, tmp_path):
    io_manager = IOManager(_copy(imported_test10, tmp_path, "a.h5"))
    frame = _write(io_manager, ["A", "B", "C"])
    assert KEY not in io_manager._in_memory
    pd.testing.assert_frame_equal(_read(io_manager), frame)


def test_result_written_at_a_daily_step_is_kept_whole(imported_test10, tmp_path):
    io_manager = IOManager(_copy(imported_test10, tmp_path, "a.h5"))
    frame = _write(io_manager, ["A"], outstep=3)
    pd.testing.assert_frame_equal(io_manager._in_memory[KEY], frame)
    pd.testing.assert_frame_equal(_read(io_manager), frame)


def test_results_in_memory_keeps_the_whole_result(imported_test10, tmp_path):
    io_manager = IOManager(
        _copy(imported_test10, tmp_path, "a.h5"), results_in_memory=True
    )
    frame = _write(io_manager, ["A"])
    pd.testing.assert_frame_equal(io_manager._in_memory[KEY], frame)
    pd.testing.assert_frame_equal(_read(io_manager), frame)


def test_test10_gives_the_same_results(imported_test10, tmp_path):
    """test10 with every result in memory and as by default: same output."""
    kept_file = _copy(imported_test10, tmp_path, "kept.h5")
    read_back_file = _copy(imported_test10, tmp_path, "read_back.h5")
    kept = IOManager(kept_file, results_in_memory=True)
    main(kept, saveall=False, jupyterlab=False)
    read_back = IOManager(read_back_file)
    main(read_back, saveall=False, jupyterlab=False)

    with pd.HDFStore(kept_file, "r") as a, pd.HDFStore(read_back_file, "r") as b:
        keys = sorted(k for k in a.keys() if k.startswith("/RESULTS/"))
        assert keys
        assert keys == sorted(k for k in b.keys() if k.startswith("/RESULTS/"))
        for key in keys:
            pd.testing.assert_frame_equal(a[key], b[key], obj=key)

    def columns_in_memory(io_manager):
        return sum(
            frame.shape[1]
            for key, frame in io_manager._in_memory.items()
            if key[0] == Category.RESULTS
        )

    assert columns_in_memory(read_back) < columns_in_memory(kept)

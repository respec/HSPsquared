# Standard library imports
from pathlib import Path
from pprint import pprint

# Third party imports
import pytest

# First party imports
from hsp2.hsp2io.time_series_readers.read_hdf_ts import HDF5Reader
from hsp2.hsp2tools.commands import import_uci, run

# Local folder imports
from .convert.regression_base import RegressTest as RegressTestBase
from .convert.regression_base import _read_test_hbn_aliases


class RegressTest(RegressTestBase):
    def _get_hsp2_data(self, test_root) -> None:
        test_root_hspf = Path(test_root) / "HSPFresults"
        hspf_uci = test_root_hspf.resolve() / f"{self.compare_case}.uci"
        assert hspf_uci.exists()

        temp_h5file = test_root_hspf / f"{self.compare_case}.h5"
        if temp_h5file.exists():
            temp_h5file.unlink()

        self.temp_h5file = temp_h5file

        import_uci(str(hspf_uci), str(self.temp_h5file))
        run(self.temp_h5file, saveall=True, compress=False)
        self.hsp2_data = HDF5Reader(
            str(self.temp_h5file), aliases=_read_test_hbn_aliases()
        )

    def _init_files(self):
        test_dir = Path(__file__).resolve().parent
        assert test_dir.name == "tests"

        test_root = test_dir / self.compare_case
        assert test_root.exists()

        self._get_hbn_data(str(test_root))
        self._get_hsp2_data(str(test_root))


@pytest.mark.parametrize(
    "case",
    [
        "test05ice",
        # "test05",
        "test05monthly",
        # "test09",
        "test05daily",
        "test10",
        "test05start",
        "test05start30",
        "test10specl",
        "test05atemp",
        "test05atemp2h",
        # "test10b",
        "test05shade",
    ],
)
def test_case(case):
    test = RegressTest(case, threads=1)
    results = test.run_test()
    test.temp_h5file.unlink()

    found = False
    mismatches = []
    for key, res in results.items():
        no_data_hsp2, no_data_hspf, match, _diff = res
        if any([no_data_hsp2, no_data_hspf]):
            continue
        if not match:
            mismatches.append((case, key, res))
        found = True
    assert found

    if mismatches:
        pprint(mismatches)
        for _cas, _key, results in mismatches:
            _, _, _, _diff = results
        raise ValueError("results don't match hspf output")

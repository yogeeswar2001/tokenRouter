"""Verify equivalent CSV and Parquet result exports."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from router.common.runs import write_results


@pytest.mark.parametrize("extension,read", [("csv", pd.read_csv), ("parquet", pd.read_parquet)])
def test_write_results_round_trip(
    tmp_path: Path, extension: str, read: Callable[[Path], pd.DataFrame]
) -> None:
    path = tmp_path / "results" / f"table.{extension}"
    table = pd.DataFrame({"model": ["one", "two"], "cost": [0.125, 0.5]}, index=[5, 6])
    write_results(path, table)
    pd.testing.assert_frame_equal(read(path), table.reset_index(drop=True))
    write_results(path, table.iloc[:1])
    pd.testing.assert_frame_equal(read(path), table.iloc[:1].reset_index(drop=True))


def test_unsupported_result_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.csv or \.parquet"):
        write_results(tmp_path / "table.json", pd.DataFrame())

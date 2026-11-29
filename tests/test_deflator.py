import pytest

from pyciam_hpc import deflator


def test_the_series_is_annual_and_has_no_gaps():
    index = deflator.series()
    assert sorted(index) == list(range(min(index), max(index) + 1))
    assert all(v > 0 for v in index.values())
    # index 2017=100
    assert index[2017] == pytest.approx(100, abs=0.05)


def test_the_file_names_its_source_and_retrieval_date():
    header = [line for line in deflator.GDPDEF.read_text().splitlines() if line.startswith("#")]
    assert any("https://fred.stlouisfed.org/series/GDPDEF" in line for line in header)
    assert any(line.startswith("# Retrieved: 20") for line in header)


def test_factor():
    index = deflator.series()
    assert deflator.factor(2019, 2019) == 1
    assert deflator.factor(2019, 2025) == index[2025] / index[2019]
    assert deflator.factor(2019, 2025) == pytest.approx(1.2396, abs=5e-5)
    assert deflator.factor(2025, 2019) == pytest.approx(1 / deflator.factor(2019, 2025))


def test_a_year_outside_the_series_fails():
    with pytest.raises(ValueError, match="gdpdef\\.csv has no 1900"):
        deflator.factor(1900, 2019)
    with pytest.raises(ValueError, match="has no 2100"):
        deflator.factor(2019, 2100)

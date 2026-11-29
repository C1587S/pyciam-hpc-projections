"""Dollar-year conversion with the US GDP implicit price deflator."""

import csv
from pathlib import Path

# US GDP implicit price deflator (BEA; FRED series GDPDEF), annual averages by year
GDPDEF = Path(__file__).resolve().parents[2] / "data" / "gdpdef.csv"


def series(path=GDPDEF):
    """{year: index} from the deflator file, whose header lines start with #."""
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {int(row["year"]): float(row["gdpdef"]) for row in rows}


def factor(from_year, to_year, path=GDPDEF):
    """What an amount in from_year dollars is multiplied by to state it in to_year dollars."""
    index = series(path)
    for year in (from_year, to_year):
        if year not in index:
            raise ValueError(
                f"{Path(path).name} has no {year}; it covers {min(index)} to {max(index)}"
            )
    return index[to_year] / index[from_year]

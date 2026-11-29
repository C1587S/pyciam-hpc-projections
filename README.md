# pyciam-hpc-projections

Reproducible pyCIAM coastal damage projections on the RCC Midway3 cluster, for the inequality and regional SCC projects.

Contents:

- `config/`: sites, projects, subsets, scenario names and pyCIAM engines.
- `container/`: the Apptainer image definition, its build script and the image check.
- `data/`: the price deflator.
- `docs/`: documentation.
- `scripts/`: the uv wrapper the justfile uses.
- `src/pyciam_hpc/`: the package and its CLI.
- `tests/`: unit tests, run on a laptop.

## Installation

```bash
git clone git@github.com:C1587S/pyciam-hpc-projections.git
cd pyciam-hpc-projections
uv sync
```

## Usage

```bash
uv run pyciam-hpc plan --site rcc --project inequality
uv run pyciam-hpc resolve --site rcc --project inequality
uv run pyciam-hpc run --site rcc --project inequality sliiders:income-local
uv run pyciam-hpc probe --site rcc --project inequality refa:income-local
```

`plan` prints what each stage reads and writes, `resolve` the resolved config and its hash. `run` runs one step and `probe` counts its unfinished tasks.

Dollar years are converted with the [US GDP implicit price deflator](https://fred.stlouisfed.org/series/GDPDEF) (BEA, FRED series GDPDEF), kept in `data/gdpdef.csv`.

## Documentation

See `docs/`: [configuration](docs/configuration.md), [running steps](docs/running.md) and [runtime image](docs/container.md). Development is in [CONTRIBUTING.md](CONTRIBUTING.md), changes in [CHANGELOG.md](CHANGELOG.md).

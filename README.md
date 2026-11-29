# pyciam-hpc-projections

Reproducible pyCIAM coastal damage projections on the RCC Midway3 cluster, for the inequality and regional SCC projects.

Contents:

- `config/`: sites, projects, subsets, scenario names and pyCIAM engines.
- `container/`: the Apptainer image definition, its build script and the image check.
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
```

`plan` prints what each stage reads and writes, `resolve` the resolved config and its hash.

## Documentation

See `docs/`: [configuration](docs/configuration.md) and [runtime image](docs/container.md). Development is in [CONTRIBUTING.md](CONTRIBUTING.md), changes in [CHANGELOG.md](CHANGELOG.md).

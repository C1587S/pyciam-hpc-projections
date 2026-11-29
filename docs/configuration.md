# Configuration

```bash
uv run pyciam-hpc plan --site local --project inequality --subset smoke --scenarios fulladapt
uv run pyciam-hpc resolve --site rcc --project inequality --set slr.samples_per_workflow=5
```

## Layers

Later layers win:

1. `config/sites/<site>.toml`: roots and read-only paths.
2. `config/projects/<name>.toml`: engine, scenarios, SLR, chunks, outputs, inputs and pyCIAM parameters.
3. `config/subsets/<name>.toml`, optional: a smaller run.
4. `--scenarios`, and `--set KEY=VALUE` with VALUE read as TOML.

Unknown keys fail, and `--set` only changes keys the files set. The hash leaves out the site and the scenarios, so a run hashes the same on the laptop and the RCC and can gain scenarios. The default run id is its first 12 characters.

## Scenarios

A scenario is one value per axis, written as an id with defaults left out: `income-global.climate-local.weights-coastal_pop_2014`.

| axis | values |
|---|---|
| income | local, own_2000_2014 (each country's 2000-2014 mean rho), global (one 2000-2014 mean) |
| climate | local, global (global-mean SLR plus local land motion) |
| weights | coastal_pop_2014, national_pop_ssp2_iiasa_2010; only with global income |
| refa | shared (default, from local income), own |
| method | full (default), rescale (storm costs rescaled afterwards; only with own_2000_2014) |

`config/scenarios.toml` names the scenarios of earlier runs, per project. Runs take local and global income and climate, coastal_pop_2014 weights, a shared refA and the full method, and refuse any other scenario before anything starts.

## Paths

Stage stores go in `<work>/<project>/<run id>/stores`, named by what decides their contents, so scenarios share what they can:

```
slr/climate-<climate>.zarr              stage 1
sliiders/<income>.zarr                  stage 2
sliiders-seg/<refa>.zarr                stage 2
refa/<refa>.zarr                        stage 3
runs/<scenario id>/costs-by-case.zarr   stages 4 and 5
runs/<scenario id>/costs-filtered.zarr  stage 6
```

Finals go to `<outputs>/<project>/<run id>/<scenario id>.zarr`, plus `_gadmid` and `_gadmid_coastal` views. Writes outside the work and outputs roots, or under a read-only path, are refused.

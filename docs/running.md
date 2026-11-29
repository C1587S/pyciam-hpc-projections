# Running steps

```bash
uv run pyciam-hpc plan --site rcc --project inequality --scenarios fulladapt
uv run pyciam-hpc run --site rcc --project inequality sliiders:income-local
uv run pyciam-hpc run --site rcc --project inequality refa:income-local --template
uv run pyciam-hpc run --site rcc --project inequality refa:income-local --shard 0/50
uv run pyciam-hpc probe --site rcc --project inequality refa:income-local
```

`plan` lists the steps in order. `run` and `probe` take a step name and the same layers as `plan`.

## Steps

| stage | step | writes |
|---|---|---|
| 1 | `slr`, `slr:climate-global` | the SLR stores |
| 2 | `sliiders:<income>` | the input store with the exposure renamed and, for global income, one rho |
| 2 | `sliiders-seg:<refa>` | that store collapsed to segments |
| 3 | `refa:<refa>` | refA by segment and sample |
| 4 | `calc:<scenario id>` | costs and NPV of the ten solve cases, for the output years |
| 5 | `optimize:<scenario id>` | the least-cost case of each segment, in the same store |
| 6 | `aggregate:<scenario id>` | the output cases by impact region, with the gadmid views |

The stages do not produce the SLR stores; a project gives them as existing results.

Stage 2 steps write a whole store, which appears only once complete. Stages 3 to 6 fill their stores in tasks of whole chunks:

- `--template` writes the empty stores and stops;
- `--shard K/N` runs the unfinished tasks of shard K of N. Shards never share a chunk, so they run at the same time;
- with neither, the step writes its stores and runs every task.

## Completeness

A task is finished when the chunk files it writes exist. `probe` counts the unfinished tasks and exits 1 if there are any; running a shard again runs only those.

Stage 4 refuses a task whose refA is not written, stage 5 a segment stage 4 has not finished, and stage 6 null costs.

## Manifest

The first `run` writes `manifest.json` in the run folder: the resolved config and its hash, the code version and commit, the dollar years with the deflator factor, and the size and metadata checksum of each input and existing result. A run folder keeps one config: `run` refuses a config with another hash.

Each `run` also leaves a file under `records/<step>/` with its command, times, outcome, SLURM ids, the code and pyCIAM commits, the image's build record, and the CPU with the instruction sets NumPy uses on it. NumPy's `pow`, `exp` and `log` differ in the last digit between CPUs with and without AVX-512, which shows in the last digits of NPV.

## In the image

The package runs from the clone:

```bash
module load apptainer
apptainer exec --cleanenv --bind /project/cil,/scratch/midway3 \
    --env PYTHONPATH=$PWD/src --env PYTHONDONTWRITEBYTECODE=1 $IMG \
    python -m pyciam_hpc run --site rcc --project inequality sliiders:income-local
```

# Running steps

```bash
uv run pyciam-hpc plan --site rcc --project inequality --scenarios fulladapt
uv run pyciam-hpc run --site rcc --project inequality sliiders:income-local
uv run pyciam-hpc run --site rcc --project inequality refa:income-local --template
uv run pyciam-hpc run --site rcc --project inequality refa:income-local --shard 0/16 --workers 16
uv run pyciam-hpc probe --site rcc --project inequality refa:income-local
uv run pyciam-hpc jobs --site rcc --project inequality
```

`plan` lists the steps in order. `run` and `probe` take a step name and the same layers as `plan`; `jobs` writes the SLURM jobs of the steps that can run.

## Steps

| stage | step | writes |
|---|---|---|
| 1 | `slr`, `slr-ncc`, `slr:climate-global` | the SLR stores |
| 1 | `binmap` | the GMSL bin map that selects a run's trajectories, an existing result |
| 2 | `sliiders:<income>` | the input store with the exposure renamed and, for global income, one rho |
| 2 | `sliiders-seg:<refa>` | that store collapsed to segments |
| 3 | `refa:<refa>` | refA by segment and sample; with the regional-scc engine by segment, under the median sea level without climate change |
| 4 | `calc:<scenario id>` | costs and NPV of the ten solve cases, for the output years |
| 5 | `optimize:<scenario id>` | the least-cost case of each segment, in the same store |
| 4, 5 | `adapt:<scenario id>` | both in one step: the costs without adaptation and of the least-cost case, for the output years |
| 6 | `aggregate:<scenario id>` | the output cases by impact region, with the gadmid views; with the regional-scc engine, the regions a run covers in full, without views |
| 7 | `percapita:<scenario id>`, `combine`, `gmsl` | per-capita damages by GMSL bin, the run's scenarios in one store, and the GMSL of each bin |

Stage 1 runs for a project that gives a store of SSP samples, `inputs.slr_samples`: every sample of each workflow and scenario on a grid of sites. `slr` keeps the site nearest to each segment, and the pairs of workflow and scenario that are not interpolated from another scenario, in the int16 millimetres pyCIAM read in earlier runs. A task is 64 sites and reads the chunk files of the samples that hold them. It refuses a site whose chunk file is absent, so a copy of that store needs only the files of the run's sites. `slr-ncc` then adds to the same store the sea level without climate change, which moves with the land alone: the scenario `slr.no_vlm_scenario` less `inputs.slr_no_vlm`, the same scenario computed without land motion, each in whole millimetres. Stages 3 and 4 wait for both variables to be whole. The inequality project gives its SLR stores as existing results.

A step runs with the engines its stage calls: stage 1 with `regional-scc`, stages 2, 3 and 6 with both, `calc` and `optimize` with `inequality`, `adapt` with `regional-scc`. Stage 2 renames the exposure for the inequality engine only; the other reads it under any year.

Stage 2 steps write a whole store, which appears only once complete. Stages 1 and 3 to 6 fill their stores in tasks of whole chunks:

- `--template` writes the empty stores and stops;
- `--shard K/N` runs the unfinished tasks of shard K of N. Shards never share a chunk, so they run at the same time;
- with neither, the step writes its stores and runs every task;
- `--workers N` runs N tasks at once, each in a process of its own.

Every process gives its numerical libraries one thread, so a job uses one core per process.

Stage 6 adds the seg_ir of a region in float32, where the order of the terms shows in the last digits. It is the order xarray gives a Dask array of the whole store in the chunks of stage 4: the seg_ir of a chunk first, then the chunks four at a time. The reference finals were added this way, and a run of part of the store gives a region the sum the whole store would. With the regional-scc engine the seg_ir of a region are added one after another in the order of the IR store, as that engine's own runs did.

## Trajectories

A project with a `[trajectories]` table runs the trajectories its bin map names: each pair of scenario and sample once, and the sea level without climate change of each of their samples. Its output keeps every model year, so the costs of all ten cases cannot be stored, and the least-cost case is that of a whole segment. An `adapt` task therefore takes a whole segment and `chunk` trajectories, gives pyCIAM `batch` of them at a time for each region, and writes two cases summed over cost types, with the case chosen. The same task writes the scenarios that start from those costs by case, each in its own store: one with `method = rescale` multiplies the storm costs by (1 - mean rho 2000-2014) / (1 - rho) and decides again.

For the segments in `debug.segments` the task also writes what it otherwise drops, the costs and NPV of every case and cost type, to `runs/<scenario id>/every-case.zarr`.

It decides as earlier runs did, on what they had stored: costs and NPV in float32, the cost types added one after another, and the NPV of a segment's regions added before no adaptation is given a tie.

Stage 7 turns the finals into damages per person by GMSL bin. For each region, year, bin and batch the bin map names a trajectory: `histclim` is the least-cost case's cost in that year under the same sample without climate change, `delta` the cost under the trajectory less that one, both divided by the population in `inputs.population`, whose region names `inputs.region_names` gives. A region without population there is left out, and a cell without people or with an empty bin is null. `combine` joins the scenarios of a run along `adapt_type`, under the names `config/scenarios.toml` gives them. `gmsl` writes the bin map's global mean sea level, `gmsl`, for the same years, batches and bins.

## Completeness

A task is finished when the chunk files it writes exist. `probe` counts the unfinished tasks and exits 1 if there are any; running a shard again runs only those.

Stage 1 refuses nulls in the samples it keeps, stage 4 a task whose refA is not written, stage 5 a segment stage 4 has not finished, and stage 6 null costs.

## Manifest

The first `run` or `jobs` writes `manifest.json` in the run folder: the resolved config and its hash, the code version and commit, the dollar years with the deflator factor, and the size and metadata checksum of each input and existing result. An input that is not there yet is recorded as absent, and the step that reads it is refused until it is. A run folder keeps one config: `run` refuses a config with another hash.

Each `run` also leaves a file under `records/<step>/` with its command, times, outcome, SLURM ids, the code and pyCIAM commits, the image's build record, and the CPU with the instruction sets NumPy uses on it. For a shard it lists the tasks finished and failed, with the median and longest task in seconds (`task_seconds`) and the peak memory of the process that used most (`peak_rss_mb`). NumPy's `pow`, `exp` and `log` differ in the last digit between CPUs with and without AVX-512, which shows in the last digits of NPV.

## SLURM

```bash
python -m pyciam_hpc jobs --site rcc --project inequality --scenarios fulladapt
bash <run>/slurm/<chain>/wave-01/submit.sh
python -m pyciam_hpc jobs --site rcc --project inequality --partition cil,amd
```

`jobs` runs in the image, where there is no `sbatch`: it writes job scripts under `<run>/slurm/<chain>/` and prints the command that submits them. Nothing is submitted before that command runs.

A wave holds the unfinished steps whose inputs are finished: one job for a stage 2 step; for a later step a job that writes its stores, if they are missing, and an array with one element per shard that has unfinished tasks, which runs `cpus` of them at once. The wave's last job, the gate, starts when the others end, whatever their outcome. It writes the next wave and submits it. The chain ends when every step is finished, and the gate fails when a step is still unfinished after `rounds` submissions. One chain at a time per run folder.

The jobs make the steps of the last stage and what those read, step by step back. An existing result reads nothing, so a step that only existing results read is not made: with a scenario's final given as existing, its stages 4 and 5 are left out, and with refA given, the segment store it is computed from.

Each wave folder keeps its scripts and `jobs.txt`, the job ids; logs go to `<run>/logs/<chain>/`. A job does not take the environment of the shell that submits it (`--export=NONE`), and the package runs in the image with `--cleanenv`.

The site file's `[slurm]` sets the account, `rounds`, the command that runs the package, and the image of each engine. `[slurm.partitions]` gives each partition its QOS and what a user's jobs may hold there: nodes, with their cores and memory, hours, and jobs submitted at a time. A job runs in one partition, with its QOS, and an array runs at once the elements that fit those nodes; `jobs` refuses a wave the partition does not take.

`--partition` takes one or several of them, and the first is the default. With several, as in `cil,amd`, the first takes the single jobs and the elements of each array are shared: an element goes to the first partition that runs it at once with those already placed, so cil fills before amd.

`[slurm.jobs]` gives each kind of step `task_seconds`, the time of one task, its `shards`, and `cpus` and `mem`: an element runs `cpus` tasks at once, each in a process with a core and `mem` of its own. A job asks for twice the time of its tasks plus ten minutes. Where the tasks of a step differ in length, `task_seconds` is the time of a task of weight one and a job asks for that of its heaviest element: an `adapt` task weighs its regions by its trajectories, in thousands. Where they differ in what they hold, a process takes `mem` and `task_mem` for each unit of size of the step's largest task: an `adapt` task's size is the regions of its segment. The records give the numbers to set them from. `[slurm.projects.<project>]` gives the steps of a project what they take there, in place of those.

## In the image

The package runs from the clone:

```bash
module load apptainer
apptainer exec --cleanenv --bind /project/cil,/scratch/midway3 \
    --env PYTHONPATH=$PWD/src --env PYTHONDONTWRITEBYTECODE=1 $IMG \
    python -m pyciam_hpc run --site rcc --project inequality sliiders:income-local
```

## Reference runs

```bash
python -m pyciam_hpc jobs --site rcc --project inequality --subset milestone1 --partition cil
```

On cil, subset `milestone1` gives what earlier runs gave, bit for bit: the two input stores of stage 2, fulladapt's costs and optimal case, and glocal's final and views on the 136 impact regions the subset covers in full. Three results differ in their last digit:

- refA, in 71 of 304,000 cells, by one unit in the last place. pyCIAM interpolates sea level between the years of the SLR store with SciPy, and 1.18.0 computes it as a weighted mean of the two years; the earlier refA is what `y_lo + slope * (x - x_lo)` gives.
- fulladapt's NPV, at 4 pairs of seg_ir and sample, each on one of those refA cells, by 3e-16 of its value.
- global's final, in 6 of 117,504,000 cells, by one unit in the last place of float32.

On amd NPV differs in more cells, as under Manifest.

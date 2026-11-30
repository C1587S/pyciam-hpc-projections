"""SLURM jobs for the steps of a run, in waves that a gate job chains.

A wave holds the steps whose inputs are finished: a job for a store step, an array for a
task step, each element running its shard's tasks a few at a time in processes of their
own. Its gate runs when the wave's jobs end, writes the next wave and submits it, until
every step is finished or one is still unfinished after its rounds. sbatch runs outside
the image, so the package writes the scripts and a shell script submits them.
"""

import collections
import datetime
import shlex
from dataclasses import dataclass
from pathlib import Path

from pyciam_hpc import manifest, stages
from pyciam_hpc.config import ConfigError
from pyciam_hpc.paths import RUN_ID, Step, fill

# a job asks for MARGIN times its tasks' time, plus OVERHEAD seconds to start
MARGIN, OVERHEAD = 2, 600


class Stopped(RuntimeError):
    """Steps are unfinished and none of them can be submitted."""


@dataclass(frozen=True)
class Work:
    """What is left of a step: its unfinished tasks, the elements of its array of n shards
    that own them, and the most tasks one element has. A store step is one task."""

    step: Step
    left: int
    total: int
    elements: tuple[int, ...] = ()
    n: int = 1
    tasks: int = 1
    stores: bool = False

    @property
    def file(self):
        return self.step.name.replace(":", "_")


def survey(config, paths):
    """The unfinished steps that can run now, and the names of those waiting for them."""
    jobs = _settings(config).jobs
    writer, finished, ready, waiting = {}, set(), [], []
    for step in paths.plan():
        needs = {writer[path] for path in step.reads.values() if path in writer}
        # after its needs: stage 5 reads the store it writes, which stage 4 wrote before
        writer.update(dict.fromkeys(step.writes.values(), step.name))
        if step.existing:
            finished.add(step.name)
        elif not needs <= finished:
            waiting.append(step.name)
        else:
            if step.kind not in jobs:
                raise ConfigError(f"site.slurm.jobs has no {step.kind}")
            work = _work(stages.load(config, paths, step), jobs[step.kind].shards)
            if work:
                ready.append(work)
            else:
                finished.add(step.name)
    return ready, waiting


def _work(runner, shards):
    step = runner.step
    if isinstance(runner, stages.StoreStep):
        return None if runner.done() else Work(step, 1, 1)
    grid = runner.grid()
    stores = not all(Path(path).exists() for path in step.writes.values())
    left = grid.tasks() if stores else runner.unfinished()
    if not left:
        return None
    n = min(shards, grid.columns)
    owners = collections.Counter(grid.owner(task, n) for task in left)
    return Work(step, len(left), len(grid), tuple(sorted(owners)), n, max(owners.values()), stores)


def write_wave(config, paths, layers, partition=None, chain=None, log=print):
    """Write the next wave of a chain, a new one if none is given, and return the script
    that submits it; None when every step is finished."""
    slurm = _settings(config)
    partition = partition or next(iter(slurm.partitions))
    for name in partition.split(","):
        if name not in slurm.partitions:
            raise ConfigError(f"partition {name!r} is not one of {', '.join(slurm.partitions)}")
    chain = chain or datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    if not RUN_ID.fullmatch(chain):
        raise ConfigError(f"chain {chain!r}: letters, digits, '.', '_' and '-' only")
    folder = paths.slurm / chain
    waves = sorted(folder.glob("wave-*"))

    ready, waiting = survey(config, paths)
    if not ready and not waiting:
        log("every step is finished")
        return None
    spent = [
        w for w in ready if sum((d / f"{w.file}.sbatch").exists() for d in waves) >= slurm.rounds
    ]
    if spent:
        lines = [f"{w.step.name}: {w.left} of {w.total} tasks unfinished" for w in spent]
        raise Stopped(
            f"unfinished after {slurm.rounds} rounds, see {paths.logs / chain}:\n  "
            + "\n  ".join(lines)
        )

    render = _Render(config, paths, slurm, partition, chain, layers)
    wave = folder / f"wave-{len(waves) + 1:02d}"
    wave.mkdir(parents=True)
    (paths.logs / chain).mkdir(parents=True, exist_ok=True)
    submit = ["#!/bin/bash", "set -euo pipefail", f"cd {shlex.quote(str(wave))}", "ids=()"]
    log(f"chain {chain}, wave {len(waves) + 1}, partition {partition}:")
    for work in ready:
        name, after = shlex.quote(work.step.name), ""
        if work.stores:
            (wave / f"{work.file}.stores.sbatch").write_text(render.step(work, stores=True))
            submit += [_sbatch(f"{work.file}.stores.sbatch", f"{name} stores")]
            after = "--dependency=afterok:$id --kill-on-invalid-dep=yes "
        (wave / f"{work.file}.sbatch").write_text(render.step(work))
        submit += [_sbatch(f"{after}{work.file}.sbatch", name)]
        size = f"{len(work.elements)} of {work.n} shards" if work.elements else "1 job"
        cpus = render.cpus(work)
        size += f" of {cpus} cores" if cpus > 1 else ""
        log(f"  {work.step.name}: {work.left} of {work.total} tasks, {size}")
    (wave / "gate.sbatch").write_text(render.gate(folder, len(waves) + 1))
    submit += [_sbatch('--dependency=afterany:$(IFS=:; echo "${ids[*]}") gate.sbatch', "gate")]
    (wave / "submit.sh").write_text("\n".join(submit) + "\n")
    if waiting:
        log(f"waiting: {', '.join(waiting)}")
    log(f"submit with:\n  bash {wave / 'submit.sh'}")
    return wave / "submit.sh"


def _settings(config):
    if config.site.slurm is None:
        raise ConfigError(f"sites/{config.site.name}.toml has no [slurm]")
    return config.site.slurm


def _sbatch(arguments, label):
    """Submit, keep the id for the gate, and list it in the wave's jobs.txt."""
    return (
        f"id=$(sbatch --parsable {arguments}); id=${{id%%;*}}; "
        f'ids+=("$id"); echo "$id" {label} | tee -a jobs.txt'
    )


def memory(mem, cpus):
    """The memory of a job whose processes, one per core, each take mem."""
    return f"{int(mem[:-1]) * cpus}{mem[-1]}"


def limit(seconds):
    """A time limit as SLURM reads it, in whole minutes."""
    minutes = -(-seconds // 60)
    days, minutes = divmod(minutes, 24 * 60)
    return f"{days}-{minutes // 60:02d}:{minutes % 60:02d}:00"


def ranges(elements):
    """Array elements as SLURM lists them: 0-3,7,9-10."""
    out, start, last = [], None, None
    for i in [*sorted(elements), None]:
        if start is not None and i != last + 1:
            out.append(str(start) if start == last else f"{start}-{last}")
            start = None
        if start is None:
            start = i
        last = i
    return ",".join(out)


class _Render:
    """The text of a wave's job scripts."""

    def __init__(self, config, paths, slurm, partition, chain, layers):
        self.paths, self.slurm, self.partition, self.chain = paths, slurm, partition, chain
        self.cores = sum(slurm.partitions[name] for name in set(partition.split(",")))
        self.layers = shlex.join(layers)
        if config.engine not in slurm.images:
            raise ConfigError(f"site.slurm.images has no {config.engine}")
        for name in ("gate", "stores"):
            if name not in slurm.jobs:
                raise ConfigError(f"site.slurm.jobs has no {name}")
        values = {name: str(path) for name, path in paths.roots.items()}
        values["repo"] = str(manifest.REPO)
        values["image"] = fill(slurm.images[config.engine], values, "site.slurm.images")
        self.command = fill(slurm.command, values, "site.slurm.command")

    def _script(self, name, job, tasks, log, lines, array=None, cpus=1):
        """A job of `cpus` processes that run `tasks` tasks, one after another each."""
        header = [
            f"--job-name={self.paths.run.name}.{name}",
            f"--account={self.slurm.account}",
            f"--partition={self.partition}",
            # not the environment of the shell that submits, which a gate's is in turn
            "--export=NONE",
            "--ntasks=1",
            f"--cpus-per-task={cpus}",
            f"--mem={memory(job.mem, cpus)}",
            f"--time={limit(OVERHEAD + MARGIN * -(-tasks // cpus) * job.task_seconds)}",
            f"--output={self.paths.logs / self.chain / log}",
        ]
        if array:
            header.append(f"--array={array}")
        return (
            "\n".join(
                [
                    "#!/bin/bash",
                    *(f"#SBATCH {option}" for option in header),
                    "",
                    # before set -u, which module commands do not survive
                    self.slurm.setup,
                    "set -euo pipefail",
                    # the image binds the outputs root, which has to exist
                    f"mkdir -p {shlex.quote(str(self.paths.outputs))}",
                    f"cd {shlex.quote(str(manifest.REPO))}",
                    *lines,
                ]
            )
            + "\n"
        )

    def step(self, work, stores=False):
        job = self.slurm.jobs[work.step.kind]
        run = f"{self.command} run {self.layers} {shlex.quote(work.step.name)}"
        if stores:
            log = f"{work.file}.stores-%j.out"
            return self._script("stores", self.slurm.jobs["stores"], 1, log, [f"{run} --template"])
        if not work.elements:
            return self._script(work.step.kind, job, 1, f"{work.file}-%j.out", [run])
        cpus = self.cpus(work)
        array, at_once = ranges(work.elements), max(1, self.cores // cpus)
        if at_once < len(work.elements):
            array += f"%{at_once}"
        run += f" --shard ${{SLURM_ARRAY_TASK_ID}}/{work.n}"
        return self._script(
            work.step.kind,
            job,
            work.tasks,
            f"{work.file}-%A_%a.out",
            [f"{run} --workers {cpus}" if cpus > 1 else run],
            array,
            cpus,
        )

    def cpus(self, work):
        """The cores of each element of a step's array: no more than it has tasks."""
        return min(self.slurm.jobs[work.step.kind].cpus, work.tasks)

    def gate(self, folder, number):
        following = shlex.quote(str(folder / f"wave-{number + 1:02d}" / "submit.sh"))
        lines = [
            f"{self.command} jobs {self.layers} --partition {self.partition} --chain {self.chain}",
            f"if [ -f {following} ]; then bash {following}; fi",
        ]
        return self._script("gate", self.slurm.jobs["gate"], 1, f"gate-{number:02d}-%j.out", lines)

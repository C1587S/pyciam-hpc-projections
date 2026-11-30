import json
import re
import shlex
import subprocess

import pytest
from conftest import OVERRIDES

from pyciam_hpc import cli, manifest, slurm
from pyciam_hpc import config as cfg
from pyciam_hpc.config import ConfigError

CALC = "calc:income-local.climate-local"
AGGREGATE = "aggregate:income-local.climate-local"
ARRAY = re.compile(r"^#SBATCH --array=([\d,-]+)(%\d+)?$", re.MULTILINE)


def jobs(*extra, scenarios=("fulladapt",)):
    argv = ["jobs", "--site", "test", "--project", "inequality", "--scenarios", *scenarios]
    for override in OVERRIDES:
        argv += ["--set", override]
    return cli.main([*argv, "--run-id", "r1", *extra])


def elements(script):
    """The array elements a job script asks for; one None for a job that is no array."""
    match = ARRAY.search(script.read_text())
    if not match:
        return [None]
    out = []
    for part in match.group(1).split(","):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def run_job(script):
    """Run a job script's command in this process, once per array element."""
    (line,) = [x for x in script.read_text().splitlines() if x.startswith("pyciam-hpc ")]
    return [
        cli.main(shlex.split(line.replace("${SLURM_ARRAY_TASK_ID}", str(element)))[1:])
        for element in elements(script)
    ]


def run_wave(submit, skip=()):
    """What sbatch and SLURM do with a wave: its jobs in order, then its gate. Returns the
    gate's exit code and the script of the wave it wrote, if any."""
    wave = submit.parent
    *names, gate = re.findall(r"(\S+\.sbatch)\)", submit.read_text())
    assert gate == "gate.sbatch"
    for name in names:
        if name not in skip:
            assert set(run_job(wave / name)) == {0}, name
    (code,) = run_job(wave / gate)
    following = wave.parent / f"wave-{int(wave.name[-2:]) + 1:02d}" / "submit.sh"
    assert f"if [ -f {following} ]; then bash {following}; fi" in (wave / gate).read_text()
    return code, following if following.exists() else None


def first_wave(paths):
    (submit,) = paths.slurm.glob("*/wave-01/submit.sh")
    return submit


def test_time_limits_and_array_elements():
    # 197 tasks of 54 s, twice over, plus ten minutes
    assert slurm.limit(600 + 2 * 197 * 54) == "0-06:05:00"
    assert slurm.limit(660) == "0-00:11:00"
    assert slurm.limit(3 * 86400 + 61) == "3-00:02:00"
    assert slurm.ranges([9, 0, 1, 2, 3, 7, 10]) == "0-3,7,9-10"
    assert slurm.ranges([5]) == "5"
    assert slurm.memory("3G", 16) == "48G" and slurm.memory("500M", 1) == "500M"


def test_a_wave_holds_the_steps_whose_inputs_are_finished(run, model):
    paths = run(["fulladapt", "glocal"])
    ready, waiting = slurm.survey(paths.config, paths)
    assert [w.step.name for w in ready] == [
        "sliiders:income-global.weights-coastal_pop_2014",
        "sliiders:income-local",
    ]
    assert waiting[:2] == ["sliiders-seg:income-local", "refa:income-local"]
    assert len(waiting) == 8
    assert all((w.left, w.total, w.elements) == (1, 1, ()) for w in ready)


def test_a_chain_runs_every_step(run, model, capsys):
    paths = run()
    assert jobs() == 0
    out = capsys.readouterr().out
    assert "wave 1, partition cil:\n  sliiders:income-local: 1 of 1 tasks, 1 job\n" in out
    assert "waiting: sliiders-seg:income-local, refa:income-local, calc:" in out
    submit = first_wave(paths)
    assert out.endswith(f"submit with:\n  bash {submit}\n")
    assert paths.manifest.is_file()

    waves = []
    while submit:
        waves.append({p.name.removesuffix(".sbatch") for p in submit.parent.glob("*.sbatch")})
        code, submit = run_wave(submit)
        assert code == 0
    scenario = "income-local.climate-local"
    assert waves == [
        {"gate", "sliiders_income-local"},
        {"gate", "sliiders-seg_income-local"},
        {"gate", "refa_income-local", "refa_income-local.stores"},
        {"gate", f"calc_{scenario}", f"calc_{scenario}.stores"},
        {"gate", f"optimize_{scenario}"},
        {"gate", f"aggregate_{scenario}", f"aggregate_{scenario}.stores"},
    ]
    assert capsys.readouterr().out.endswith("every step is finished\n")
    assert slurm.survey(paths.config, paths) == ([], [])
    # the last step's element ran its two tasks at once, in two processes
    records = (paths.records / "aggregate" / scenario).glob("*.json")
    stores, entry = sorted((json.loads(p.read_text()) for p in records), key=len)
    assert stores["command"][-1] == "--template" and "workers" not in stores
    assert entry["workers"] == 2 and sorted(entry["tasks"]["done"]) == [[0], [1]]
    # nothing is left to write
    assert jobs() == 0
    assert len(list(paths.slurm.iterdir())) == 1


def test_scripts_ask_for_what_the_site_sets(run, model):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    assert jobs("--partition", "amd", "--chain", "c1") == 0
    wave = paths.slurm / "c1" / "wave-01"
    text = (wave / "refa_income-local.sbatch").read_text()
    assert text.splitlines()[:11] == [
        "#!/bin/bash",
        "#SBATCH --job-name=r1.refa",
        "#SBATCH --account=cil",
        "#SBATCH --partition=amd",
        "#SBATCH --export=NONE",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=4G",
        # four segments in chunks of two: a column of two tasks for each of the two shards
        f"#SBATCH --time={slurm.limit(600 + 2 * 2 * 120)}",
        f"#SBATCH --output={paths.logs}/c1/refa_income-local-%A_%a.out",
        "#SBATCH --array=0-1",
    ]
    assert text.endswith(" refa:income-local --shard ${SLURM_ARRAY_TASK_ID}/2\n")
    assert f"mkdir -p {paths.outputs}\n" in text
    stores = (wave / "refa_income-local.stores.sbatch").read_text()
    assert "--array" not in stores and stores.endswith(" refa:income-local --template\n")
    assert "#SBATCH --job-name=r1.stores\n#" in stores and "#SBATCH --mem=8G\n" in stores
    assert "#SBATCH --time=0-00:20:00\n" in stores
    gate = (wave / "gate.sbatch").read_text()
    assert "--partition amd --chain c1\n" in gate and "#SBATCH --job-name=r1.gate\n" in gate
    # no job takes the environment of the shell, or the gate, that submits it
    assert all("#SBATCH --export=NONE\n" in script.read_text() for script in wave.glob("*.sbatch"))
    assert (paths.logs / "c1").is_dir()
    for script in wave.iterdir():
        subprocess.run(["bash", "-n", str(script)], check=True)


def layers():
    argv = ["--site", "test", "--project", "inequality", "--scenarios", "fulladapt"]
    for override in OVERRIDES:
        argv += ["--set", override]
    return [*argv, "--run-id", "r1"]


def test_submitting_a_wave_chains_its_jobs(run, model, tmp_path, monkeypatch):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    assert jobs("--chain", "c1") == 0
    # an sbatch that numbers the jobs from 101 and keeps what it was asked
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        f'#!/bin/bash\necho "$@" >> {tmp_path}/asked\n'
        f'echo "$((100 + $(wc -l < {tmp_path}/asked)));cluster"\n'
    )
    (bin_dir / "sbatch").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{subprocess.os.environ['PATH']}")
    wave = paths.slurm / "c1" / "wave-01"
    subprocess.run(["bash", str(wave / "submit.sh")], check=True, capture_output=True)
    assert (tmp_path / "asked").read_text().splitlines() == [
        "--parsable refa_income-local.stores.sbatch",
        "--parsable --dependency=afterok:101 --kill-on-invalid-dep=yes refa_income-local.sbatch",
        "--parsable --dependency=afterany:101:102 gate.sbatch",
    ]
    assert (wave / "jobs.txt").read_text().splitlines() == [
        "101 refa:income-local stores",
        "102 refa:income-local",
        "103 gate",
    ]


def test_a_gate_submits_the_wave_it_wrote(run, model, tmp_path):
    fake = tmp_path / "fake"
    # a command that passes on what the job has of SLURM's variables, as the rcc site's does
    passed = " ".join(f"${{{name}:+--env {name}=${name}}}" for name in manifest.SLURM[:2])
    paths = run(overrides=[f'site.slurm.command="{fake} {passed}"'])
    following = paths.slurm / "c1" / "wave-02"
    # in place of the package: the next wave, whose submission leaves a mark
    fake.write_text(
        f"#!/bin/bash\nmkdir -p {following}\necho 'echo \"$0\" > {tmp_path}/submitted' "
        f'> {following}/submit.sh\necho "$@" > {tmp_path}/asked\n'
    )
    fake.chmod(0o755)
    slurm.write_wave(paths.config, paths, ["--run-id", "r1"], chain="c1", log=lambda _: None)
    gate = paths.slurm / "c1" / "wave-01" / "gate.sbatch"
    env = {k: v for k, v in subprocess.os.environ.items() if not k.startswith("SLURM_")}
    subprocess.run(["bash", str(gate)], check=True, env={**env, "SLURM_JOB_ID": "77"})
    asked = "--env SLURM_JOB_ID=77 jobs --run-id r1 --partition cil --chain c1\n"
    assert (tmp_path / "asked").read_text() == asked
    assert (tmp_path / "submitted").read_text() == f"{following}/submit.sh\n"
    # a gate that finds nothing more to submit ends well; one that stops fails
    fake.write_text("#!/bin/bash\nexit 0\n")
    (following / "submit.sh").unlink()
    subprocess.run(["bash", str(gate)], check=True)
    fake.write_text("#!/bin/bash\nexit 1\n")
    assert subprocess.run(["bash", str(gate)], check=False).returncode == 1


def test_a_step_is_submitted_again_for_its_unfinished_shards_until_its_rounds(run, model, capsys):
    paths = run()
    assert jobs("--chain", "c1") == 0
    submit = first_wave(paths)
    for _ in range(3):
        code, submit = run_wave(submit)
    # stage 4 has run; one of its chunks is lost
    refa = "refa_income-local.sbatch"
    assert code == 0 and f"{CALC.replace(':', '_')}.sbatch" in submit.read_text()
    (paths.refa(paths.config.scenarios[0]) / "refA" / "0.1").unlink()
    capsys.readouterr()
    assert jobs("--chain", "c2") == 0
    out = capsys.readouterr().out
    # the shard that owns the chunk, and nothing that reads refA
    assert "  refa:income-local: 1 of 4 tasks, 1 of 2 shards\n" in out
    assert f"waiting: {CALC}, optimize:" in out
    wave = paths.slurm / "c2" / "wave-01"
    assert sorted(p.name for p in wave.glob("*.sbatch")) == ["gate.sbatch", refa]
    assert "#SBATCH --array=1\n" in (wave / refa).read_text()
    # its jobs fail twice: the first gate submits it again, the second stops the chain
    code, submit = run_wave(wave / "submit.sh", skip=[refa])
    assert code == 0 and submit == paths.slurm / "c2" / "wave-02" / "submit.sh"
    capsys.readouterr()
    code, submit = run_wave(submit, skip=[refa])
    assert (code, submit) == (1, None)
    err = capsys.readouterr().err
    assert "unfinished after 2 rounds" in err and f"see {paths.logs}/c2" in err
    assert "refa:income-local: 1 of 4 tasks unfinished" in err


def test_an_array_holds_the_cores_of_its_partitions(run, model, capsys):
    paths = run()
    for kind in ("sliiders", "sliiders-seg"):
        assert cli.main(["run", *layers(), f"{kind}:income-local"]) == 0
    assert cli.main(["run", *layers(), "refa:income-local"]) == 0
    script = f"{CALC.replace(':', '_')}.sbatch"
    assert jobs("--chain", "c1") == 0
    # three columns, three shards of a core each, on the two cores of cil
    assert "#SBATCH --array=0-2%2\n" in (paths.slurm / "c1" / "wave-01" / script).read_text()
    assert jobs("--chain", "c2", "--partition", "cil,amd") == 0
    wave = paths.slurm / "c2" / "wave-01"
    text = (wave / script).read_text()
    assert "#SBATCH --partition=cil,amd\n" in text and "#SBATCH --array=0-2\n" in text
    assert "--partition cil,amd --chain c2\n" in (wave / "gate.sbatch").read_text()
    # elements of two cores: one at a time on cil
    capsys.readouterr()
    assert jobs("--chain", "c3", "--set", "site.slurm.jobs.calc.cpus=2") == 0
    assert f"{CALC}: 6 of 6 tasks, 3 of 3 shards of 2 cores\n" in capsys.readouterr().out
    assert "#SBATCH --array=0-2%1\n" in (paths.slurm / "c3" / "wave-01" / script).read_text()


def test_an_element_runs_as_many_tasks_at_once_as_it_has_cores(run, model):
    paths = run()
    for kind in ("sliiders", "sliiders-seg", "refa", "calc", "optimize"):
        for step in [s.name for s in paths.plan() if s.kind == kind]:
            assert cli.main(["run", *layers(), step]) == 0
    assert jobs("--chain", "c1") == 0
    wave = paths.slurm / "c1" / "wave-01"
    text = (wave / f"{AGGREGATE.replace(':', '_')}.sbatch").read_text()
    # one shard of two tasks, both at once: one round of tasks, with memory for each
    assert "#SBATCH --cpus-per-task=2\n#SBATCH --mem=64G\n" in text
    assert f"#SBATCH --time={slurm.limit(600 + 2 * 1 * 900)}\n" in text
    assert text.endswith(f" {AGGREGATE} --shard ${{SLURM_ARRAY_TASK_ID}}/1 --workers 2\n")
    # no more cores than an element has tasks
    (paths.costs_by_case(paths.config.scenarios[0]) / "npv" / "0.0.0.0.0.0").unlink()
    assert jobs("--chain", "c2", "--set", "site.slurm.jobs.calc.cpus=8") == 0
    text = (paths.slurm / "c2" / "wave-01" / f"{CALC.replace(':', '_')}.sbatch").read_text()
    assert "#SBATCH --cpus-per-task=1\n#SBATCH --mem=4G\n" in text and "--workers" not in text


def test_jobs_refuses_what_the_site_does_not_have(run, capsys):
    run()
    assert jobs("--partition", "caslake") == 2
    assert "partition 'caslake' is not one of cil, amd" in capsys.readouterr().err
    assert jobs("--partition", "cil,caslake") == 2
    assert "partition 'caslake' is not one of cil, amd" in capsys.readouterr().err
    assert jobs("--chain", "a/b") == 2
    assert "chain 'a/b'" in capsys.readouterr().err
    paths = run(overrides=['site.slurm.images={other="/x.sif"}'])
    with pytest.raises(ConfigError, match=r"site\.slurm\.images has no inequality"):
        slurm.write_wave(paths.config, paths, [])
    assert not paths.slurm.exists()
    config = cfg.resolve("local", "inequality")
    assert config.site.slurm is None
    with pytest.raises(ConfigError, match=r"sites/local.toml has no \[slurm\]"):
        slurm.survey(config, None)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ('site.slurm.jobs.calc.mem="4GB"', "mem = '4GB' is not like 4G or 500M"),
        ("site.slurm.jobs.calc.shards=0", "task_seconds, shards and cpus must be positive"),
        ("site.slurm.jobs.calc.cpus=0", "task_seconds, shards and cpus must be positive"),
        ("site.slurm.rounds=0", "rounds and the cores of each partition must be positive"),
        ("site.slurm.partitions.amd=0", "the cores of each partition must be positive"),
        ("site.slurm.partitions={}", "account and partitions must not be empty"),
    ],
)
def test_slurm_settings_are_checked(override, message):
    with pytest.raises(ConfigError, match=message):
        cfg.resolve("rcc", "inequality", overrides=[override])


def test_the_rcc_site_bills_cil_and_has_every_kind_of_job():
    site = cfg.resolve("rcc", "inequality").site.slurm
    assert site.account == "cil" and list(site.partitions) == ["cil", "amd", "caslake"]
    assert sorted(site.jobs) == sorted(
        ["gate", "stores", "sliiders", "sliiders-seg", "refa", "calc", "optimize", "aggregate"]
    )
    assert site.command.startswith("apptainer exec --cleanenv --bind {cil}:{cil}:ro,")
    assert "module load apptainer" in site.setup
    assert "\n" not in site.command and site.command.endswith(" {image} python -u -m pyciam_hpc")
    # --cleanenv would leave the records without them
    for name in manifest.SLURM:
        assert f" ${{{name}:+--env {name}=${name}}} " in site.command
    assert site.images["inequality"].endswith("-inequality.sif")

import pytest
from conftest import OVERRIDES

from pyciam_hpc import cli


def step(run, command, name, *extra):
    argv = [command, "--site", "test", "--project", "inequality", "--scenarios", "fulladapt"]
    for override in OVERRIDES:
        argv += ["--set", override]
    return cli.main([*argv, "--run-id", "r1", name, *extra])


def test_run_and_probe_a_chain_of_steps(run, model, capsys):
    calc = "calc:income-local.climate-local"
    assert step(run, "probe", "sliiders:income-local") == 1
    assert step(run, "run", "sliiders:income-local") == 0
    assert step(run, "probe", "sliiders:income-local") == 0
    assert step(run, "run", "sliiders:income-local") == 0
    assert "exists" in capsys.readouterr().out.splitlines()[-1]
    # a step whose input is not there
    assert step(run, "run", "refa:income-local") == 2
    assert "reads seg, which does not exist" in capsys.readouterr().err
    assert step(run, "run", "sliiders-seg:income-local") == 0

    # an array: the stores first, then one shard each
    assert step(run, "run", "refa:income-local", "--shard", "0/2") == 2
    assert "write its stores first, with --template" in capsys.readouterr().err
    assert step(run, "run", "refa:income-local", "--template") == 0
    assert step(run, "probe", "refa:income-local") == 1
    assert "4 of 4 tasks unfinished" in capsys.readouterr().out
    assert step(run, "run", "refa:income-local", "--shard", "0/2") == 0
    assert "shard 0/2, 2 unfinished tasks" in capsys.readouterr().out
    assert step(run, "probe", "refa:income-local") == 1
    assert step(run, "run", "refa:income-local", "--shard", "1/2") == 0
    assert step(run, "probe", "refa:income-local") == 0
    assert step(run, "run", "refa:income-local", "--shard", "1/2") == 0
    assert "0 unfinished tasks" in capsys.readouterr().out

    # one process: stores and every task
    assert step(run, "run", calc) == 0
    assert step(run, "probe", calc) == 0
    assert step(run, "run", calc, "--overwrite") == 2
    assert step(run, "run", calc.replace("calc", "optimize")) == 0
    assert step(run, "run", calc.replace("calc", "aggregate")) == 0
    assert step(run, "probe", calc.replace("calc", "aggregate")) == 0
    capsys.readouterr()


def test_run_refuses_what_does_not_run(run, capsys):
    assert step(run, "run", "slr") == 2
    assert "slr is an existing result and does not run" in capsys.readouterr().err
    assert step(run, "run", "refa:income-global") == 2
    assert "is not a step of this run; steps: slr, sliiders:income-local" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        step(run, "run", "sliiders:income-local", "--shard", "2/2")
    assert "'2/2' is not K/N with K below N" in capsys.readouterr().err


def test_plan_tells_existing_results_from_writes(capsys):
    assert cli.main(["plan", "--site", "local", "--project", "inequality"]) == 0
    out = capsys.readouterr().out
    assert "\n  exists slr: /Volumes/cil/coastal/pyciam/references/" in out
    assert "\n  writes refa: " in out
    argv = ["plan", "--site", "local", "--project", "inequality", "--existing"]
    assert cli.main([*argv, "refa:income-local=/x/refa.zarr"]) == 0
    assert "\n  exists refa: /x/refa.zarr" in capsys.readouterr().out

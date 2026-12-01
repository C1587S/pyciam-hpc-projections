import json

from pyciam_hpc import cli


def test_resolve_prints_the_config_and_hash(capsys):
    assert cli.main(["resolve", "--site", "rcc", "--project", "inequality"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run"].endswith(f"/inequality/{out['hash'][:12]}")
    assert out["scenarios"][-1] == "income-local.climate-local"


def test_plan_prints_each_stage(capsys):
    argv = ["plan", "--site", "local", "--project", "inequality", "--subset", "smoke"]
    assert cli.main([*argv, "--scenarios", "fulladapt", "--run-id", "smoke1"]) == 0
    out = capsys.readouterr().out
    for stage in range(1, 7):
        assert f"\nstage {stage} " in out
    assert "/Volumes/cil/coastal/pyciam/inputs/legacy/sliiders-ir.zarr" in out


def test_config_errors_exit_2(capsys):
    assert cli.main(["plan", "--site", "rcc", "--project", "inequality", "--set", "x=1"]) == 2
    assert "the config files set no x" in capsys.readouterr().err


def test_plan_says_which_input_is_not_set(capsys):
    assert cli.main(["plan", "--site", "rcc", "--project", "regional-scc"]) == 0
    out = capsys.readouterr().out
    assert "reads  samples: " in out
    assert "reads  coastal_gadmids: inputs.coastal_gadmids is not set" in out

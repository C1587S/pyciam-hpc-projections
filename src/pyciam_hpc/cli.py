"""pyciam-hpc: resolve a run's configuration and show where it reads and writes."""

import argparse
import json
import sys

from pyciam_hpc import config as cfg
from pyciam_hpc.paths import STAGES, RunPaths


def _layers(parser):
    parser.add_argument("--site", required=True, help="config/sites/<site>.toml")
    parser.add_argument("--project", required=True, help="config/projects/<name>.toml")
    parser.add_argument("--subset", help="config/subsets/<name>.toml")
    parser.add_argument("--scenarios", nargs="+", metavar="NAME", help="names or ids")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        dest="overrides",
        help="override one key the config files set, e.g. slr.samples_per_workflow=5",
    )
    parser.add_argument("--run-id", help="default: the first 12 characters of the config hash")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pyciam-hpc", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _layers(commands.add_parser("resolve", help="print the resolved config and its hash"))
    _layers(commands.add_parser("plan", help="print what each stage reads and writes"))
    args = parser.parse_args(argv)

    try:
        config = cfg.resolve(args.site, args.project, args.subset, args.overrides, args.scenarios)
        paths = RunPaths(config, args.run_id or config.hash[:12])
        steps = paths.plan()
    except cfg.ConfigError as e:
        print(f"pyciam-hpc: {e}", file=sys.stderr)
        return 2

    if args.command == "resolve":
        print(
            json.dumps({"hash": config.hash, "run": str(paths.run), **config.to_dict()}, indent=2)
        )
        return 0
    print(f"run {paths.run}\noutputs {paths.outputs}")
    for step in steps:
        print(f"\nstage {step.stage} {STAGES[step.stage]}: {step.name}")
        for name, path in step.reads.items():
            print(f"  reads  {name}: {path}")
        for name, path in step.writes.items():
            print(f"  writes {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

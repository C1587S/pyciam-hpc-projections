"""Run a notebook in the environment of a pyCIAM engine and save it with its outputs.

    python notebooks/run.py LIBS NOTEBOOK

LIBS is a folder with ipykernel, nbclient and matplotlib, which the images do not have. In
an image, on a node with a network:

    /usr/local/bin/python3.12 -m pip install --no-cache-dir --target LIBS \
        ipykernel nbclient matplotlib

LIBS goes last on the path of the notebook's kernel, so none of its packages replaces one
of the environment, and the steps a notebook runs with the CLI do not see it.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

KERNEL = (
    "import sys; sys.path.append({libs!r}); "
    "from ipykernel.kernelapp import launch_new_instance; launch_new_instance()"
)
# what Jupyter, IPython and matplotlib would write under the home directory
HOMES = ("JUPYTER_PATH", "JUPYTER_RUNTIME_DIR", "JUPYTER_CONFIG_DIR", "IPYTHONDIR", "MPLCONFIGDIR")


def main(libs, notebook):
    libs, notebook = Path(libs).resolve(), Path(notebook).resolve()
    sys.path.append(str(libs))
    import nbformat
    from nbclient import NotebookClient

    with tempfile.TemporaryDirectory() as home:
        spec = Path(home) / "kernels" / "engine"
        spec.mkdir(parents=True)
        start = [sys.executable, "-c", KERNEL.format(libs=str(libs)), "-f", "{connection_file}"]
        # IPython keeps no history of the run
        start.append("--HistoryManager.enabled=False")
        (spec / "kernel.json").write_text(
            json.dumps({"argv": start, "display_name": "engine", "language": "python"})
        )
        os.environ.update(dict.fromkeys(HOMES, home))
        # matplotlib lists the fonts on its first import: here, not in the notebook's outputs
        import matplotlib.font_manager  # noqa: F401

        nb = nbformat.read(notebook, as_version=4)
        NotebookClient(
            nb,
            timeout=None,
            kernel_name="engine",
            record_timing=False,
            resources={"metadata": {"path": str(notebook.parent)}},
        ).execute()
        nbformat.write(nb, notebook)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])

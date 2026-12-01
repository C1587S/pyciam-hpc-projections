"""Stage 1: local sea level at the site nearest to each segment, from the store of SSP
samples.

That store holds every sample of each workflow and scenario on a grid of sites, in chunks
of many sites. pyCIAM reads one site per segment, so the step keeps those sites, and of the
pairs of workflow and scenario the ones that are not interpolated from another scenario.
"""

from functools import cached_property
from itertools import product

import numpy as np
import xarray as xr

from pyciam_hpc import probe, stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid

ENGINES = ("regional-scc",)

RAW = "sea_level_change"
# the variable pyCIAM reads, in the raw store's units
SEA_LEVEL = "lsl_msl05"
DTYPE = np.dtype("int16")
# A read of one site decompresses a chunk, and a store of single sites would be thousands
# of files. A task spans several chunks, so its sites come from few chunks of the raw store.
SITE_CHUNK = 16
TASK_SITES = 64


class SiteSeaLevel(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["slr"]

    @cached_property
    def raw(self):
        return xr.open_zarr(str(self.step.reads["samples"]), chunks=None)

    @cached_property
    def positions(self):
        """Where the sites of the run are in the raw store, in its order: the site
        nearest to each segment of the IR store, or of the subset's segments."""
        from pyCIAM.io import get_nearest_slrs

        econ = xr.open_zarr(str(self.step.reads["sliiders_ir"]), chunks=None)
        where = econ[["seg_lon", "seg_lat"]].to_dataframe()
        subset = self.config.subset.segments
        if subset:
            segs = zarrio.strings(econ.seg.values)
            missing = sorted(set(subset) - set(segs))
            if missing:
                raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the IR store")
            where = where[np.isin(segs, subset)]
        # as pyCIAM matches them when it reads the store this step writes
        nearest = get_nearest_slrs(self.raw.rename(location="site_id"), where)
        return np.unique(self.raw.indexes["location"].get_indexer(nearest.values))

    @cached_property
    def pairs(self):
        """(workflow, scenario) positions of the pairs that are their own source, with
        the names the store gives them."""
        source = self.raw.correlation_source.transpose("workflow", "scenario").values
        workflows, scenarios = self.raw.workflow.values, self.raw.scenario.values
        kept = [
            (w, s)
            for w in range(len(workflows))
            for s in range(len(scenarios))
            if source[w, s] == scenarios[s]
        ]
        if not kept:
            raise stages.StepError("the sample store has no scenario that is its own source")
        names = [f"{scenarios[s]}_{workflows[w]}" for w, s in kept]
        return np.array(kept).T, names

    def templates(self):
        raw, where = self.raw, {"location": self.positions}
        coords = {
            "site_id": raw.location.values[self.positions],
            "sample": raw["sample"].values,
            "year": raw.year.values,
            "scenario": self.pairs[1],
        }
        ds = zarrio.template(coords, {"site_id": SITE_CHUNK}, {SEA_LEVEL: (tuple(coords), DTYPE)})
        # pyCIAM finds the nearest site from these, and converts from the units it is told
        ds = ds.assign_coords({c: ("site_id", raw[c].isel(where).values) for c in ("lon", "lat")})
        ds[SEA_LEVEL].attrs["units"] = raw[RAW].attrs["units"]
        return {self.store: ds}

    def grid(self):
        sizes = {"site_id": len(self.positions)}
        return TaskGrid(sizes, {"site_id": SITE_CHUNK}, {"site_id": TASK_SITES}, column="site_id")

    def targets(self):
        return [stages.Target(self.store, SEA_LEVEL)]

    @cached_property
    def layout(self):
        """The raw array's chunks, and how many sites one holds."""
        array = probe.read_array(self.step.reads["samples"], RAW)
        return array, array.chunks[array.dims.index("location")]

    def chunk_files(self, task):
        """The chunk files of the raw store that hold the sites of a task."""
        array, along = self.layout
        files = []
        for block in np.unique(self.positions[task.region["site_id"]] // along):
            first = int(block) * along
            select = {"location": slice(first, first + 1)}
            files += [array.file(index) for index in product(*array.ranges(select))]
        return files

    def run(self, task):
        positions = self.positions[task.region["site_id"]]
        # a chunk file that is absent would read as nulls of a store that has none there
        absent = [f for f in self.chunk_files(task) if not f.is_file()]
        if absent:
            raise stages.StepError(
                f"the sample store lacks {len(absent)} chunk files of these sites, "
                f"the first {absent[0]}"
            )
        (workflows, scenarios), names = self.pairs
        raw = self.raw[RAW].transpose("location", "sample", "year", "scenario", "workflow")
        along = self.layout[1]
        limits = np.iinfo(DTYPE)
        out = np.empty((len(positions), raw.sizes["sample"], raw.sizes["year"], len(names)), DTYPE)
        # one chunk of sites at a time: all its workflows and scenarios come with it
        for block in np.unique(positions // along):
            here = positions // along == block
            values = raw.isel(location=positions[here]).values[..., scenarios, workflows]
            if np.isnan(values).any():
                raise stages.StepError(f"nulls in the sample store at sites {positions[here]}")
            if values.min() < limits.min or values.max() > limits.max:
                raise stages.StepError(f"sea level at sites {positions[here]} is beyond {DTYPE}")
            # towards zero, as the store pyCIAM read was cast
            out[here] = values.astype(DTYPE)
        dims = ("site_id", "sample", "year", "scenario")
        block = xr.Dataset(
            {SEA_LEVEL: (dims, out)},
            coords={
                "site_id": self.raw.location.values[positions],
                "sample": self.raw["sample"].values,
                "year": self.raw.year.values,
                "scenario": names,
            },
        )
        zarrio.write_region(block, self.store)

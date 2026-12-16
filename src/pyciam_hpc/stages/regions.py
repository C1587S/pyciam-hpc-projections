"""Stage 6 with the regional-scc engine: the costs summed to impact regions, in the output
year's dollars.

The last digits of a float32 sum depend on the order of its terms. pyCIAM's own runs added
the seg_ir of a region one after another, in the order of the IR store, and so does this.
"""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import deflator, probe, stages, zarrio
from pyciam_hpc.tasks import TaskGrid

ENGINES = ("regional-scc",)

# as pyCIAM's runs chunked their finals: about 100 MB with every year and trajectory
REGION_CHUNK = 2
TASK_REGIONS = 8


class Regions(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.seg_var, self.agg_var = config.grid.seg_var, config.grid.agg_var
        self.store = step.writes["final"]
        dollars = config.dollars
        # US GDP implicit price deflator (BEA, FRED GDPDEF): store year to output year dollars
        self.factor = deflator.factor(dollars.store_year, dollars.output_year)
        self.bins = config.trajectories.keep == "bins"

    @cached_property
    def costs(self):
        return xr.open_zarr(str(self.step.reads["costs"]), chunks=None).costs

    @cached_property
    def members(self):
        """{impact region: positions in the costs store of its seg_ir, in the IR store's
        order}, for the regions the run covers in full, in the order the IR store first
        names them. A region with a seg_ir outside the run would be a part of its sum."""
        econ = xr.open_zarr(str(self.step.reads["ir"]), chunks=None)
        position = {r: i for i, r in enumerate(zarrio.strings(self.costs[self.seg_var].values))}
        members, partial = {}, set()
        pairs = zip(
            zarrio.strings(econ[self.agg_var].values),
            zarrio.strings(econ[self.seg_var].values),
            strict=True,
        )
        for region, seg_ir in pairs:
            if seg_ir in position:
                members.setdefault(region, []).append(position[seg_ir])
            else:
                partial.add(region)
        whole = {region: found for region, found in members.items() if region not in partial}
        if not whole:
            raise stages.StepError("the run covers no impact region in full")
        return whole

    def templates(self):
        costs = self.costs
        coords = {
            self.agg_var: list(self.members),
            **{d: costs[d].values for d in costs.dims if d != self.seg_var},
        }
        ds = zarrio.template(
            coords,
            {self.agg_var: REGION_CHUNK},
            {"costs": (tuple(coords), "float32")},
            zarrio.SPARSE if self.bins else None,
        )
        extra = [c for c in costs.coords if c not in costs.dims and costs[c].dims == ("scen_mc",)]
        ds = ds.assign_coords({c: ("scen_mc", zarrio.strings(costs[c].values)) for c in extra})
        ds.attrs = {"dollar_year": self.config.dollars.output_year}
        if self.factor != 1:
            ds.attrs["deflator"] = "US GDP implicit price deflator (BEA, FRED GDPDEF)"
            ds.attrs["deflator_factor"] = self.factor
        return {self.store: ds}

    def grid(self):
        sizes = {self.agg_var: len(self.members)}
        return TaskGrid(
            sizes, {self.agg_var: REGION_CHUNK}, {self.agg_var: TASK_REGIONS}, self.agg_var
        )

    def targets(self):
        return [stages.Target(self.store, "costs")]

    def run(self, task):
        regions = list(self.members)[task.region[self.agg_var]]
        array = probe.read_array(self.step.reads["costs"], "costs")
        totals = []
        for region in regions:
            total = None
            for i in self.members[region]:
                # a chunk never written would read as nulls, or as zero costs
                if probe.absent(array, {self.seg_var: slice(i, i + 1)}):
                    name = self.costs[self.seg_var].values[i]
                    raise stages.StepError(f"stages 4 and 5 have not written {name}")
                part = self.costs.isel({self.seg_var: i}).values
                nulls = np.isnan(part)
                if nulls.any() and not self.bins:
                    raise stages.StepError(f"null costs in {self.costs[self.seg_var].values[i]}")
                # the years a run does not keep are null in every seg_ir of a region
                if total is not None and not np.array_equal(nulls, np.isnan(total)):
                    name = self.costs[self.seg_var].values[i]
                    raise stages.StepError(f"{name} keeps other years than the seg_ir before it")
                # float32, one seg_ir after another
                total = part if total is None else total + part
            totals.append(total)
        total = np.stack(totals)
        if self.factor != 1:
            total = (total.astype("float64") * self.factor).astype("float32")
        dims = (self.agg_var, *(d for d in self.costs.dims if d != self.seg_var))
        coords = {self.agg_var: regions, **{d: self.costs[d].values for d in dims[1:]}}
        zarrio.write_region(xr.Dataset({"costs": (dims, total)}, coords=coords), self.store)

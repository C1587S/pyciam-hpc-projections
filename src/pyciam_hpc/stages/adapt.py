"""Stages 4 and 5 with the regional-scc engine, in one step: the costs of every adaptation
case, the least-cost case of each segment, and of the costs the two cases the finals keep.

Every case's costs in every model year are too many to store, and the least-cost case is
that of a whole segment, summed over its regions. So a task takes a whole segment and a
chunk of trajectories, holds the cases while it decides, and writes the costs without
adaptation and of the least-cost case, summed over cost types.
"""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import probe, stages, trajectories, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid

ENGINES = ("regional-scc",)

NO_ADAPTATION = "noAdaptation"
# what pyCIAM takes off the NPV of no adaptation, so that a tie goes to it
EPS = 1
# a task keeps the inputs of this many regions between its batches; a longer segment
# reads them again for each batch
KEPT_INPUTS = 32


class Adapt(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.seg_var, self.mc_dim = config.grid.seg_var, config.grid.mc_dim
        (self.scenario,) = [s for s in config.scenarios if step.key == s.id]
        self.store = step.writes[self.scenario.id]

    @cached_property
    def econ(self):
        return xr.open_zarr(str(self.step.reads["ir"]), chunks=None)

    @cached_property
    def layout(self):
        """The seg_ir of the run, in the IR store's order, and where each segment starts
        among them: the store keeps the regions of a segment together."""
        regions = zarrio.strings(self.econ[self.seg_var].values)
        segs = zarrio.strings(self.econ.seg.values)
        subset = self.config.subset.segments
        if subset:
            missing = sorted(set(subset) - set(segs))
            if missing:
                raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the IR store")
            keep = np.isin(segs, subset)
            regions, segs = regions[keep], segs[keep]
        starts = [0, *(np.flatnonzero(segs[1:] != segs[:-1]) + 1).tolist()]
        if len(set(segs[starts])) != len(starts):
            raise stages.StepError("the IR store does not keep the regions of a segment together")
        return regions, segs, starts

    @cached_property
    def trajectories(self):
        ncc = f"ncc_{self.config.slr.name}"
        return trajectories.from_binmap(
            self.step.reads["binmap"], ncc, self.mc_dim, self.config.subset.years
        )

    @cached_property
    def years(self):
        return np.asarray(self.config.output.years)

    def _chunks(self):
        return {self.seg_var: 1, "scen_mc": self.config.trajectories.chunk}

    def templates(self):
        regions, _, _ = self.layout
        coords = {
            self.seg_var: regions,
            "case": [NO_ADAPTATION, "optimalfixed"],
            "year": self.years,
            "scen_mc": trajectories.names(self.trajectories),
            **{d: self.econ[d].values for d in ("ssp", "iam")},
        }
        costs = tuple(coords)
        ds = zarrio.template(
            coords,
            self._chunks(),
            {
                "costs": (costs, "float32"),
                "optimal_case": (tuple(d for d in costs if d not in ("case", "year")), "uint8"),
            },
        )
        ds = ds.assign_coords(
            scenario=("scen_mc", zarrio.strings(self.trajectories.get_level_values("scenario"))),
            **{self.mc_dim: ("scen_mc", self.trajectories.get_level_values(self.mc_dim).values)},
        )
        return {self.store: ds}

    def grid(self):
        regions, _, starts = self.layout
        sizes = {self.seg_var: len(regions), "scen_mc": len(self.trajectories)}
        tasks = {self.seg_var: starts, "scen_mc": self.config.trajectories.chunk}
        return TaskGrid(sizes, self._chunks(), tasks, column=self.seg_var)

    def targets(self):
        return [stages.Target(self.store, name) for name in ("costs", "optimal_case")]

    def _check_refa(self, segment):
        """Refuse a segment whose refA is not written: it would read as no adaptation."""
        refa = self.step.reads["refa"]
        segs = xr.open_zarr(str(refa), chunks=None).indexes["seg"]
        i = segs.get_indexer([segment])[0]
        if i < 0:
            raise stages.StepError(f"refA has no {segment}")
        if probe.absent(probe.read_array(refa, "refA"), {"seg": slice(i, i + 1)}):
            raise stages.StepError(f"refA is not written for {segment}")

    def _inputs(self, region, pairs):
        """What pyCIAM computes one region from, for the trajectories of a task: the
        steps of its calc_all_cases, up to the costs."""
        from pyCIAM.io import load_ciam_inputs

        inputs, sea, surge = load_ciam_inputs(
            str(self.step.reads["ir"]),
            [str(self.step.reads["slr"])],
            stages.params(self.config),
            selectors={self.seg_var: [region]},
            slr_names=[self.config.slr.name],
            seg_var=self.seg_var,
            surge_lookup_store=str(self.step.reads["surge_lookup"]),
            mc_dim=self.mc_dim,
            scen_mc_filter=pairs,
            quantiles=None,
            storage_options=None,
        )
        names = trajectories.names(pairs)
        if list(sea.scen_mc.values) != names:
            raise stages.StepError(f"pyCIAM gave the trajectories of {region} in another order")
        if not bool(inputs.notnull().all().to_array("variable").all()) or sea.isnull().any():
            raise stages.StepError(f"nulls in the inputs or the sea level of {region}")
        segment = self.econ.seg.sel({self.seg_var: [region]}).values
        refa = xr.open_zarr(str(self.step.reads["refa"]), chunks=None).refA.sel(seg=segment)
        refa["seg"] = inputs["seg"].values
        return inputs, sea, surge, refa

    def _costs(self, loaded, batch):
        """Costs by case and cost type and NPV by case of one region for a batch of the
        task's trajectories, as float32: pyCIAM's own runs stored them so, and decided on
        what they read back."""
        from pyCIAM.constants import COSTTYPES, SOLVCASES
        from pyCIAM.run import calc_costs

        inputs, sea, surge, refa = loaded
        slices = self.config.trajectories.elev_slices or None
        costs = calc_costs(
            inputs,
            sea.isel(scen_mc=batch),
            surge_lookup=surge,
            elev_chunksize=slices,
            min_R_noadapt=refa,
        )
        npv = (costs.sum("costtype") * inputs.dfact).sel(year=slice(inputs.npv_start, None))
        npv = npv.sum("year").sel(case=SOLVCASES)
        costs = costs.sel(case=SOLVCASES, costtype=COSTTYPES, year=self.years)
        order = ("scen_mc", "ssp", "iam")
        costs = costs.squeeze("seg", drop=True).transpose("case", "costtype", "year", *order)
        npv = npv.squeeze("seg", drop=True).transpose("case", *order)
        if costs.isnull().any() or npv.isnull().any():
            raise stages.StepError("pyCIAM gave null costs")
        return costs.values.astype("float32"), npv.values.astype("float32")

    @staticmethod
    def totals(costs):
        """Costs summed over cost types in float32, one type after another."""
        total = costs[:, 0].copy()
        for k in range(1, costs.shape[1]):
            total += costs[:, k]
        return total

    @staticmethod
    def least_cost(npv):
        """The least-cost case of a segment from the NPV of its regions, (region, case,
        ...): summed over the regions, with no adaptation taking a tie."""
        total = npv.sum(axis=0, dtype="float64").astype("float32")
        total[0] -= np.float32(EPS)
        return total.argmin(axis=0)

    def run(self, task):
        from pyCIAM.constants import SOLVCASES

        if SOLVCASES[0] != NO_ADAPTATION:
            raise stages.StepError("pyCIAM's first case is not noAdaptation")
        regions, segs, _ = self.layout
        span = task.region[self.seg_var]
        mine = regions[span]
        pairs = self.trajectories[task.region["scen_mc"]]
        self._check_refa(segs[span][0])
        keep = len(mine) <= KEPT_INPUTS
        loaded = {region: self._inputs(region, pairs) for region in mine} if keep else {}
        size = self.config.trajectories.batch
        shape = (len(pairs), self.econ.sizes["ssp"], self.econ.sizes["iam"])
        costs = np.empty((len(mine), 2, len(self.years), *shape), "float32")
        optimal = np.empty(shape, "uint8")
        for start in range(0, len(pairs), size):
            batch = slice(start, min(start + size, len(pairs)))
            parts = [
                self._costs(loaded.get(region) or self._inputs(region, pairs), batch)
                for region in mine
            ]
            totals = [self.totals(by_type) for by_type, _ in parts]
            best = self.least_cost(np.stack([npv for _, npv in parts]))
            optimal[batch] = best
            for i, total in enumerate(totals):
                costs[i, 0, :, batch] = total[0]
                costs[i, 1, :, batch] = np.take_along_axis(total, best[None, None], axis=0)[0]
        dims = (self.seg_var, "case", "year", "scen_mc", "ssp", "iam")
        block = xr.Dataset(
            {
                "costs": (dims, costs),
                "optimal_case": (
                    (self.seg_var, "scen_mc", "ssp", "iam"),
                    np.broadcast_to(optimal, (len(mine), *shape)),
                ),
            },
            coords={
                self.seg_var: mine,
                "case": [NO_ADAPTATION, "optimalfixed"],
                "year": self.years,
                "scen_mc": trajectories.names(pairs),
                **{d: self.econ[d].values for d in ("ssp", "iam")},
            },
        )
        zarrio.write_region(block, self.store)

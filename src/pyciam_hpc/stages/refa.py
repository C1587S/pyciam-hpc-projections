"""Stage 3: refA, the adaptation height each segment has before climate change."""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid


class Refa(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["refa"]
        self.mc_dim = config.grid.mc_dim

    @cached_property
    def segs(self):
        segs = zarrio.strings(xr.open_zarr(str(self.step.reads["seg"]), chunks=None).seg.values)
        subset = self.config.subset.segments
        if not subset:
            return segs
        missing = sorted(set(subset) - set(segs))
        if missing:
            raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the seg store")
        return segs[np.isin(segs, subset)]

    @cached_property
    def samples(self):
        return stages.samples(self.config, self.step.reads["slr"])

    @cached_property
    def params(self):
        return stages.params(self.config)

    def _chunks(self):
        return {"seg": self.config.chunks.refa_seg, self.mc_dim: self.config.chunks.sample}

    def templates(self):
        dims = (self.mc_dim, "seg")
        ds = zarrio.template(
            {self.mc_dim: self.samples, "seg": self.segs}, self._chunks(), {"refA": (dims, "f8")}
        )
        # pyCIAM's calc_all_cases drops a case coordinate from refA, so the store has one
        ones = np.ones((len(self.samples), len(self.segs)), "int8")
        return {self.store: ds.assign_coords(case=(dims, ones))}

    def grid(self):
        sizes = {"seg": len(self.segs), self.mc_dim: len(self.samples)}
        return TaskGrid(sizes, self._chunks(), self._chunks(), column="seg")

    def targets(self):
        return [stages.Target(self.store, "refA")]

    def run(self, task):
        from pyCIAM.run import get_refA

        get_refA(
            (self.segs[task.region["seg"]], self.samples[task.region[self.mc_dim]]),
            output_path=str(self.store),
            econ_input_path=str(self.step.reads["seg"]),
            slr_input_path=str(self.step.reads["slr"]),
            params=self.params,
            surge_input_path=str(self.step.reads["surge_lookup"]),
            mc_dim=self.mc_dim,
            diaz_inputs=False,
            eps=1,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
        )

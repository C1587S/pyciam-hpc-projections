"""Stage 2: the SLIIDERS stores pyCIAM reads, one per income, and their collapse to segments."""

import xarray as xr

from pyciam_hpc import registry
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages import StoreStep

ENGINES = ("inequality", "regional-scc")

# The inequality engine's collapse reads the exposure cross-section, observed in 2014,
# under these names; the other engine finds it under any year.
RENAMES = {"inequality": {"K_2014": "K_2019", "pop_2014": "pop_2019"}}
RHO_YEARS = slice(2000, 2014)
SEG_CHUNK = 100


def exposed(ds):
    """The population cross-section of the store, whatever year names it."""
    (name,) = [v for v in ds.data_vars if v.startswith("pop_") and "scale" not in v]
    return ds[name]


def global_rho(ds, weights):
    """rho averaged over 2000-2014, then across countries with population weights."""
    if weights != "coastal_pop_2014":
        raise ConfigError(f"weights={weights}: the stages do not support it")
    # observed population below 20 m, by country; countries without a segment get no weight
    pop = exposed(ds).sum("elev").groupby(ds.seg_country).sum().load()
    rho = ds.rho.sel(year=RHO_YEARS).mean("year").load()
    countries = sorted(set(rho.country.values) & set(pop.seg_country.values))
    pop = pop.sel(seg_country=countries).rename({"seg_country": "country"})
    return rho.sel(country=countries).weighted(pop).mean("country")


class IRStore(StoreStep):
    """The input store as the engine reads it and, for global income, with one rho for all."""

    def dataset(self):
        income, weights = registry.income_of(self.step.key)
        source = self.step.reads["sliiders_ir"]
        ds = xr.open_zarr(str(source), chunks=None)
        names = RENAMES.get(self.config.engine, {})
        ds = ds.rename({old: new for old, new in names.items() if old in ds.data_vars})
        # without one, pyCIAM would compute a vsl of its own from ypcc
        if self.config.vsl.source == "store" and "vsl" not in ds.data_vars:
            raise ConfigError(f"vsl.source = 'store', but {source} has no vsl")
        if income == "global":
            ds["rho"] = global_rho(ds, weights).expand_dims(country=ds.country, year=ds.year)
        elif income != "local":
            raise ConfigError(f"income={income}: the stages do not support it")
        return ds


class SegStore(StoreStep):
    """The IR store collapsed to segments, which refA reads."""

    def dataset(self):
        from pyCIAM.utils import collapse_econ_inputs_to_seg

        seg = collapse_econ_inputs_to_seg(
            str(self.step.reads["ir"]),
            None,
            seg_var_subset=None,
            output_chunksize=SEG_CHUNK,
            seg_var=self.config.grid.seg_var,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
        )
        return seg.chunk({"seg": SEG_CHUNK})

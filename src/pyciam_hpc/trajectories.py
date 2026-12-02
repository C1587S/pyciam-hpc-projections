"""The SLR trajectories a GMSL bin map selects for a run."""

import pandas as pd
import xarray as xr

from pyciam_hpc import zarrio
from pyciam_hpc.config import ConfigError


def from_binmap(path, ncc, mc_dim, years=()):
    """(scenario, sample) of every trajectory, in the order pyCIAM gives a list of them:
    sorted, the scenario without climate change among the others.

    The bin map names a scenario and a sample for each year, bin and batch. A run takes
    each pair once, of `years` only when given, and the scenario `ncc`, without climate
    change, with every sample of those pairs.
    """
    binmap = xr.open_zarr(str(path), chunks=None)
    if years:
        missing = sorted(set(years) - set(binmap.year.values.tolist()))
        if missing:
            raise ConfigError(f"subset.years: {missing[:3]} are not years of {path}")
        binmap = binmap.sel(year=list(years))
    scenario = zarrio.strings(binmap.scenario.values).ravel()
    sample = binmap[mc_dim].values.ravel()
    # a bin with too few draws for a batch leaves its cell empty
    filled = ~pd.isna(sample) & ~pd.Series(scenario).isin(["", "nan"]).values
    pairs = pd.MultiIndex.from_arrays(
        [scenario[filled], sample[filled].astype(int)], names=["scenario", mc_dim]
    ).unique()
    if not len(pairs):
        raise ConfigError(f"{path} names no trajectory")
    without = pd.MultiIndex.from_product(
        [[ncc], pairs.get_level_values(mc_dim).unique()], names=pairs.names
    )
    return pairs.union(without)


def names(index):
    """The name pyCIAM gives each trajectory: <scenario>_<sample>."""
    return [f"{scenario}_{sample}" for scenario, sample in index]

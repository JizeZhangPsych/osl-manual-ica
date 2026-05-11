"""Tiny self-contained helpers (inlined from semp.utils so this package has
no semp dependency)."""
from pathlib import Path

import numpy as np


def ensure_dir(dirname):
    """Create ``dirname`` (and parents) if it doesn't already exist.

    Returns True if a new directory was created, False otherwise.
    """
    if isinstance(dirname, str):
        dirname = Path(dirname)
    if not dirname.is_dir():
        dirname.mkdir(parents=True, exist_ok=True)
        return True
    return False


def proc_userargs(userargs, default, strict=True):
    """Merge ``userargs`` over ``default``.

    Parameters
    ----------
    userargs : dict | None
    default  : dict   --- the canonical key set + default values
    strict   : bool   --- if True, raise KeyError on unexpected user keys
    """
    out = dict(default)
    for k, v in (userargs or {}).items():
        if strict and k not in default:
            raise KeyError(
                f"Unexpected manual_ica userarg {k!r}. "
                f"Allowed keys: {sorted(default)}"
            )
        out[k] = v
    return out


def mean_psd_in_band(psd_row, freqs, center, half_width):
    """Mean of a 1-D PSD over ``[center - half_width, center + half_width]``.

    Falls back to the value at the nearest frequency bin if no bins fall in
    the interval.
    """
    mask = (freqs >= (center - half_width)) & (freqs <= (center + half_width))
    if not mask.any():
        return psd_row[np.argmin(np.abs(freqs - center))]
    return psd_row[mask].mean()

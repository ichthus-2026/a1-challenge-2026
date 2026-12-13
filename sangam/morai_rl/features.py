"""GT Sophy feature vector dispatcher.

Two layouts coexist:
  - "ghost"  (default, OBS_DIM=582): 31-proprio paper-aligned (main lineage,
    used by ghost obstacle / multicar / phase3 ckpts)
  - "solo22" (OBS_DIM=573): 22-proprio compact layout (gyuil branch lineage,
    used by state-based 1-2/2-3 tick variable-adapt ckpts)

Select via env var `MORAI_FEATURES_MODE` BEFORE importing morai_rl.features:

    import os
    os.environ["MORAI_FEATURES_MODE"] = "solo22"
    from morai_rl import features  # now exposes 573-layout

Or via a --features-mode CLI flag before any features-using import.
All module-level constants and functions of the chosen variant are re-exported here, so existing call sites
(`features.OBS_DIM`, `features.build_obs(...)`, etc.) work unchanged.
"""

import os as _os

_MODE = _os.environ.get("MORAI_FEATURES_MODE", "ghost").lower()
if _MODE not in ("ghost", "solo22"):
    raise RuntimeError(
        f"MORAI_FEATURES_MODE={_MODE!r} not recognized; expected 'ghost' or 'solo22'"
    )

if _MODE == "solo22":
    from morai_rl._features_solo22 import *  # noqa: F401,F403
    from morai_rl import _features_solo22 as _impl
else:
    from morai_rl._features_ghost import *  # noqa: F401,F403
    from morai_rl import _features_ghost as _impl

# Re-export underscore-prefixed names too (private helpers some callers use).
for _name in dir(_impl):
    if _name.startswith("__"):
        continue
    if _name not in globals():
        globals()[_name] = getattr(_impl, _name)
del _impl, _name, _MODE, _os

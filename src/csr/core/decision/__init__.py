"""Decision layer shared by articles 2-4: net utility under a cost ratio, show/no-show rules,
conformal selection and IPW utility on randomized data. Score-agnostic: article 3 passes tau
where article 2 passes p, with the same threshold k = c_show / v = p* (see utility.py)."""
from csr.core.decision.utility import (  # noqa: F401
    Sweep,
    best_cut,
    k_from_vc,
    net_value,
    normalized_utility,
    nu_area,
    nu_curve,
    p_star,
    r_from_vc,
    r_grid,
    threshold_sweep,
    utility,
    value_curve,
    value_utility,
)

import numpy as np
from scipy.optimize import minimize


def minimize_signed(objective, params, data, iterations):
    result = minimize(objective, params, args=data, jac=True,
                      bounds=[(0.1, 1.05)] + [(None, None)] * 4,
                      options={"maxiter": iterations, "ftol": 1e-10, "gtol": 1e-7})
    return result.x, np.array([result.nit, result.nfev, int(not result.success)], dtype=np.int64)

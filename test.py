import polyfit_cpp
import numpy as np

x = np.array([0, 1, 2, 3], dtype=float)
y = np.array([1, 3, 7, 13], dtype=float)

coeffs = polyfit_cpp.polyfit(x, y, 2)
print(coeffs)

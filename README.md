import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import gumbel_r

# Rainfall data (mm)
rain = np.array([
8,10.5,21,18.1,9.8,24.7,17.2,
17.9,13.9,18.6,46.5,13,9.4,2.9,
20.2,6.8,36.6,8.8,8.9,6.7,27.9,
10.9,12.6,11.9,54.8,30,12,23,
4,26,18,18,24,33,46,
7,16,10,23,48,40,38,
10
])

# Fit Gumbel distribution
params = gumbel_r.fit(rain)

# Return periods
T = np.array([10,20,50,100])
P = 1 - 1/T

# Design rainfall
design_rain = gumbel_r.ppf(P, *params)

results = pd.DataFrame({
    "Return Period (years)": T,
    "Design Rainfall (mm)": design_rain
})

print(results)

# Plot
x = np.linspace(min(rain), max(rain), 100)
plt.hist(rain, bins=10, density=True, alpha=0.5)
plt.plot(x, gumbel_r.pdf(x, *params))
plt.xlabel("Rainfall (mm)")
plt.ylabel("Density")
plt.title("Gumbel Distribution Fit")
plt.show()

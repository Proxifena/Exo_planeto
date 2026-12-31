import lightkurve as lk
import numpy as np
import matplotlib.pyplot as plt

# 1. Search & Download (Skipping raw TPF cleaning by grabbing PDCSAP light curve)
search_result = lk.search_lightcurve("TIC 261136679", mission="TESS", author="SPOC")
lc = search_result[0].download()

# 2. Clean Data (Remove NaNs, normalize brightness to 1.0, and flatten stellar variability)
lc_clean = lc.remove_nans().normalize().flatten(window_length=401)

# 3. BLS Periodogram (Search for repeating box-shaped dips)
periodogram = lc_clean.to_periodogram(method="bls", period=np.arange(1, 10, 0.001))
best_period = periodogram.period_at_max_power
best_t0 = periodogram.transit_time_at_max_power
best_depth = periodogram.depth_at_max_power

print(f"Detected Period: {best_period:.4f}")
print(f"Transit Depth: {best_depth:.6f}")

# 4. Phase Fold (Stack all transits on top of each other to boost signal)
folded_lc = lc_clean.fold(period=best_period, epoch_time=best_t0)
folded_lc.bin(time_bin_size=0.01).scatter()
plt.title(f"Phase-Folded Transit (Period: {best_period:.2f})")
plt.show()

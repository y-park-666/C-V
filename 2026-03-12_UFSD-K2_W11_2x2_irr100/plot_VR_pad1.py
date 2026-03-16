import numpy as np
import matplotlib.pyplot as plt
import os

filepath = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2026-03-12_UFSD-K2_W11_2x2_irr100\CV_LCR+PAU_UFSD-K2_W11_2x2_irr100_2026-03-12_1000Hz_pad1.txt"
output_path = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2026-03-12_UFSD-K2_W11_2x2_irr100\VR_plot_pad1_-30to0V.png"

# Load data skipping the header row
data = np.loadtxt(filepath, skiprows=1)

v = data[:, 0]
r = data[:, 2]

# Filter voltage from -30V to 0V
mask = (v >= -30) & (v <= 0)
v_filtered = v[mask]
r_filtered = r[mask]

# Sort the values to ensure the line plot connects points in order
sort_idx = np.argsort(v_filtered)
v_filtered = v_filtered[sort_idx]
r_filtered = r_filtered[sort_idx]

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(v_filtered, r_filtered, marker='.', linestyle='-', color='b', markersize=8)
plt.xlabel('Voltage (V)', fontsize=14)
plt.ylabel(r'Resistance ($\Omega$)', fontsize=14)
plt.title(f'V-R Graph (-30V to 0V)\n{os.path.basename(filepath)}', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# Save the plot
plt.savefig(output_path, dpi=300)
print(f"Plot saved successfully to:\n{output_path}")

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import pandas as pd


def get_gain_layer_depletion(v, c,
                             slope_search_range=(-19, -17),
                             baseline_range=(-15, -10)):

    # Smooth capacitance
    if len(c) > 15:
        c_smooth = savgol_filter(c, 15, 3)
    else:
        c_smooth = c

    # derivative
    dcdv = np.gradient(c_smooth, v)

    # steep slope region
    mask = (v >= slope_search_range[0]) & (v <= slope_search_range[1])
    if np.sum(mask) < 5:
        return (np.nan,) * 6

    idx_local = np.argmax(np.abs(dcdv[mask]))
    idx = np.where(mask)[0][idx_local]

    # ---- NEW: local linear fit instead of single-point tangent ----
    fit_range = slice(max(idx-2,0), min(idx+3,len(v)))

    v_fit = v[fit_range]
    c_fit = c_smooth[fit_range]

    slope_tangent, intercept_tangent = np.polyfit(v_fit, c_fit, 1)

    # baseline region (plateau)
    mask_base = (v >= baseline_range[0]) & (v <= baseline_range[1])
    if np.sum(mask_base) < 5:
        return (np.nan,) * 6

    v_base = v[mask_base]
    c_base = c_smooth[mask_base]

    slope_base, intercept_base = np.polyfit(v_base, c_base, 1)

    if slope_tangent == slope_base:
        return (np.nan,) * 6

    # intersection
    v_gl = (intercept_base - intercept_tangent) / (slope_tangent - slope_base)
    c_gl = slope_tangent * v_gl + intercept_tangent

    return v_gl, c_gl, slope_tangent, intercept_tangent, slope_base, intercept_base


# Data directory
data_dir = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2026-03-12_UFSD-K2_W11_2x2_irr50"
os.chdir(data_dir)

txt_files = glob.glob("*.txt")
txt_files.sort()

results = []
vgl_list = []

for file in txt_files:

    data = np.loadtxt(file, skiprows=1)

    v = data[:, 0]
    c = data[:, 1]
    r = data[:, 2]

    # forward sweep only
    min_idx = np.argmin(v)
    v = v[:min_idx+1]
    c = c[:min_idx+1]
    r = r[:min_idx+1]

    label = file.split("1000Hz_")[-1].replace(".txt", "")

    # VGL calculation
    v_gl, c_gl, m1, b1, m2, b2 = get_gain_layer_depletion(v, c)

    item = {
        "file": file,
        "Pad": label,
        "v": v, "c": c, "r": r,
        "V_GL": v_gl, "c_gl": c_gl,
        "m1": m1, "b1": b1, "m2": m2, "b2": b2
    }
    results.append(item)

    if not np.isnan(v_gl):
        vgl_list.append(v_gl)

if len(vgl_list) > 0:
    mean_vgl = float(np.mean(vgl_list))
    std_vgl = float(np.std(vgl_list, ddof=1)) if len(vgl_list) > 1 else 0.0

    print(f"\nMean V_GL = {mean_vgl:.2f} V ± {std_vgl:.2f} V")

    valid_results = []
    outliers = []
    for item in results:
        v_gl = item["V_GL"]
        if np.isnan(v_gl) or (std_vgl > 0 and np.abs(v_gl - mean_vgl) > 3 * std_vgl):
            outliers.append(item)
        else:
            valid_results.append(item)

    if len(outliers) > 0:
        print("\nOutlier pads:")
        for o in outliers:
            val = f"{o['V_GL']:.3f}" if not np.isnan(o['V_GL']) else "NaN"
            print(f"  {o['Pad']}: V_GL = {val}")
else:
    print("No valid V_GL values found")
    valid_results = results
    mean_vgl = np.nan

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

if not np.isnan(mean_vgl):
    ax1.set_title(f'C-V (Mean $V_{{GL}}$ = {mean_vgl:.2f} V)')

csv_results = []

for item in valid_results:
    v = item["v"]
    c = item["c"]
    r = item["r"]
    label = item["Pad"]
    v_gl = item["V_GL"]
    c_gl = item["c_gl"]
    m1, b1 = item["m1"], item["b1"]
    m2, b2 = item["m2"], item["b2"]

    p = ax1.plot(v, c, marker='.', label=label, markersize=3)
    color = p[0].get_color()

    csv_results.append([label, v_gl])

    if not np.isnan(v_gl):
        ax1.plot(v_gl, c_gl, 'X', color=color,
                 markersize=8, markeredgecolor='black')

        v_ext = np.linspace(-55, 5, 200)

        ax1.plot(v_ext, m1 * v_ext + b1,
                 '--', color=color, alpha=0.7)
        ax1.plot(v_ext, m2 * v_ext + b2,
                 '--', color=color, alpha=0.7)

    # 1/C²
    inv_c2 = 1.0 / (c**2)
    ax2.plot(v, inv_c2, marker='.', color=color,
             markersize=3, label=label)

    # R
    ax3.plot(v, r, marker='.', color=color,
             markersize=3, label=label)

# Save results
df = pd.DataFrame(csv_results, columns=["Pad", "V_GL"])
df.to_csv("vgl_results.csv", index=False)
print("Saved valid V_GL results to vgl_results.csv")

# Plot formatting
ax1.set_xlabel('Voltage (V)')
ax1.set_ylabel('Capacitance (F)')
# Set y axis to show from 0 to 0.5 nF
ax1.set_ylim(0, 0.5e-9)
if len(valid_results) <= 30: 
    ax1.legend()
ax1.grid(True)

ax2.set_xlabel('Voltage (V)')
ax2.set_ylabel('1/C$^2$ (1/F$^2$)')
ax2.set_title('1/C$^2$ - V')
if len(valid_results) <= 30:
    ax2.legend()
ax2.grid(True)

ax3.set_xlabel('Voltage (V)')
ax3.set_ylabel(r'Resistance ($\Omega$)')
ax3.set_title('R - V')
if len(valid_results) <= 30:
    ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.savefig('all_data_plot.png', dpi=300)

print("Saved plot: all_data_plot.png")

# Histogram of VGL
valid_vgl = [r[1] for r in csv_results if not np.isnan(r[1])]
if len(valid_vgl) > 0:
    plt.figure(figsize=(6,4))
    plt.hist(valid_vgl, bins=10)
    plt.xlabel("V_GL (V)")
    plt.ylabel("Count")
    plt.title("Gain Layer Depletion Voltage Distribution")
    plt.grid(True)

    plt.savefig("vgl_distribution.png", dpi=300)

    print("Saved histogram: vgl_distribution.png")
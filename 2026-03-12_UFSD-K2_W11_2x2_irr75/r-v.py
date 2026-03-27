import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import pandas as pd


def get_gain_layer_depletion_rv(v, r,
                                 slope_search_range=(-17, -15),
                                 baseline_range=(-12, -5)):
    # Smooth resistance
    if len(r) > 15:
        r_smooth = savgol_filter(r, 15, 3)
    else:
        r_smooth = r

    # Derivative
    drdv = np.gradient(r_smooth, v)

    # Steep slope region
    mask = (v >= slope_search_range[0]) & (v <= slope_search_range[1])
    if np.sum(mask) < 5:
        return (np.nan,) * 6

    idx_local = np.argmax(np.abs(drdv[mask]))
    idx = np.where(mask)[0][idx_local]

    # Local linear fit around steepest point
    fit_range = slice(max(idx-2, 0), min(idx+3, len(v)))
    v_fit = v[fit_range]
    r_fit = r_smooth[fit_range]
    slope_tangent, intercept_tangent = np.polyfit(v_fit, r_fit, 1)

    # Baseline region (plateau)
    mask_base = (v >= baseline_range[0]) & (v <= baseline_range[1])
    if np.sum(mask_base) < 5:
        return (np.nan,) * 6

    v_base = v[mask_base]
    r_base = r_smooth[mask_base]
    slope_base, intercept_base = np.polyfit(v_base, r_base, 1)

    if slope_tangent == slope_base:
        return (np.nan,) * 6

    # Intersection
    v_gl = (intercept_base - intercept_tangent) / (slope_tangent - slope_base)
    r_gl = slope_tangent * v_gl + intercept_tangent

    return v_gl, r_gl, slope_tangent, intercept_tangent, slope_base, intercept_base


# Data directory
data_dir = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2026-03-12_UFSD-K2_W11_2x2_irr75"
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

    # Forward sweep only
    min_idx = np.argmin(v)
    v = v[:min_idx+1]
    c = c[:min_idx+1]
    r = r[:min_idx+1]

    # Filter to -30V to 0V
    mask_rv = (v >= -30) & (v <= 0)
    v_rv = v[mask_rv]
    r_rv = r[mask_rv]

    label = file.split("1000Hz_")[-1].replace(".txt", "")

    v_gl, r_gl, m1, b1, m2, b2 = get_gain_layer_depletion_rv(v_rv, r_rv)

    item = {
        "file": file,
        "Pad": label,
        "v": v_rv, "r": r_rv,
        "V_GL": v_gl, "r_gl": r_gl,
        "m1": m1, "b1": b1, "m2": m2, "b2": b2
    }
    results.append(item)

    if not np.isnan(v_gl):
        vgl_list.append(v_gl)

if len(vgl_list) > 0:
    mean_vgl = float(np.mean(vgl_list))
    std_vgl = float(np.std(vgl_list, ddof=1)) if len(vgl_list) > 1 else 0.0
    print(f"\nMean V_GL (R-V) = {mean_vgl:.2f} V ± {std_vgl:.2f} V")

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
    print("No valid V_GL values found from R-V")
    valid_results = results
    mean_vgl = np.nan

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 6))

title = f'R-V (Mean $V_{{GL}}$ = {mean_vgl:.2f} V)' if not np.isnan(mean_vgl) else 'R-V'
ax.set_title(title)

csv_results = []

for item in valid_results:
    v = item["v"]
    r = item["r"]
    label = item["Pad"]
    v_gl = item["V_GL"]
    r_gl = item["r_gl"]
    m1, b1 = item["m1"], item["b1"]
    m2, b2 = item["m2"], item["b2"]

    p = ax.plot(v, r, marker='.', label=label, markersize=3)
    color = p[0].get_color()

    csv_results.append([label, v_gl])

    if not np.isnan(v_gl):
        # Intersection marker
        ax.plot(v_gl, r_gl, 'X', color=color,
                markersize=8, markeredgecolor='black')

        # Tangent and baseline extrapolation lines
        v_ext = np.linspace(-30, 0, 300)
        ax.plot(v_ext, m1 * v_ext + b1, '--', color=color, alpha=0.7)
        ax.plot(v_ext, m2 * v_ext + b2, '--', color=color, alpha=0.7)

ax.set_xlabel('Voltage (V)')
ax.set_ylabel(r'Resistance ($\Omega$)')
ax.set_xlim(-30, 0)
ax.grid(True)
if len(valid_results) <= 30:
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig('rv_vgl_plot.png', dpi=300)
print("Saved plot: rv_vgl_plot.png")

# Save CSV
df = pd.DataFrame(csv_results, columns=["Pad", "V_GL"])
df.to_csv("vgl_rv_results.csv", index=False)
print("Saved results: vgl_rv_results.csv")

# Histogram
valid_vgl = [row[1] for row in csv_results if not np.isnan(row[1])]
if len(valid_vgl) > 0:
    plt.figure(figsize=(6, 4))
    plt.hist(valid_vgl, bins=10)
    plt.xlabel("V_GL (V)")
    plt.ylabel("Count")
    plt.title("Gain Layer Depletion Voltage Distribution (R-V)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("vgl_rv_distribution.png", dpi=300)
    print("Saved histogram: vgl_rv_distribution.png")
import os
import glob
import matplotlib.pyplot as plt
import numpy as np

def get_gain_layer_depletion(v, c, region1_range=(-23, -20), region2_range=(-20, -10)):
    # Filter for Region 1
    mask1 = (v >= region1_range[0]) & (v <= region1_range[1])
    v1 = v[mask1]
    c1 = c[mask1]
    
    # Filter for Region 2
    mask2 = (v >= region2_range[0]) & (v <= region2_range[1])
    v2 = v[mask2]
    c2 = c[mask2]
    
    if len(v1) < 2 or len(v2) < 2:
        return (np.nan,) * 6
    
    slope1, intercept1 = np.polyfit(v1, c1, 1)
    slope2, intercept2 = np.polyfit(v2, c2, 1)
    
    if slope1 == slope2:
        return (np.nan,) * 6
        
    v_gl = (intercept2 - intercept1) / (slope1 - slope2)
    c_gl = slope1 * v_gl + intercept1
    return v_gl, c_gl, slope1, intercept1, slope2, intercept2

# Directory containing the data
data_dir = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2025-10-31_UFSD-K2_W3_2x2"
os.chdir(data_dir)

txt_files = glob.glob("*.txt")
txt_files.sort()

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

vgl_values = []

for file in txt_files:
    data = np.loadtxt(file, skiprows=1)
    v = data[:, 0]
    c = data[:, 1]
    r = data[:, 2]
    
    # Find the index of the minimum voltage to separate forward and return sweeps
    min_idx = np.argmin(v)
    v = v[:min_idx+1]
    c = c[:min_idx+1]
    r = r[:min_idx+1]
    
    label = file.split("1000Hz_")[-1].replace(".txt", "")
    
    p = ax1.plot(v, c, marker='.', label=label, markersize=3)
    color = p[0].get_color()
    
    # Calculate Vgl
    v_gl, c_gl, m1, b1, m2, b2 = get_gain_layer_depletion(v, c)
    if not np.isnan(v_gl):
        vgl_values.append(v_gl)
        ax1.plot(v_gl, c_gl, 'X', color=color, markersize=8, markeredgecolor='black')
        
        # Plot the tangent lines that form the intersection
        v_ext_1 = np.linspace(-26, v_gl + 2, 10)
        v_ext_2 = np.linspace(v_gl - 2, -5, 10)
        ax1.plot(v_ext_1, m1 * v_ext_1 + b1, '--', color=color, alpha=0.5, linewidth=1)
        ax1.plot(v_ext_2, m2 * v_ext_2 + b2, '--', color=color, alpha=0.5, linewidth=1)
    
    inv_c2 = 1.0 / (c**2)
    ax2.plot(v, inv_c2, marker='.', label=label, color=color, markersize=3)
    
    ax3.plot(v, r, marker='.', label=label, color=color, markersize=3)

# Add Mean Vgl to terminal and to the plot title
if vgl_values:
    mean_vgl = np.mean(vgl_values)
    std_vgl = np.std(vgl_values)
    print(f"Mean V_GL: {mean_vgl:.2f} V ± {std_vgl:.2f} V")
    ax1.set_title(f'C-V Characteristics (Mean $V_{{GL}}$ = {mean_vgl:.2f} V)')
else:
    print("Could not calculate any V_GL values.")
    ax1.set_title('C-V Characteristics')

ax1.set_xlabel('Voltage (V)')
ax1.set_ylabel('Capacitance (F)')
ax1.legend()
ax1.grid(True)

ax2.set_xlabel('Voltage (V)')
ax2.set_ylabel('1/C$^2$ (1/F$^2$)')
ax2.set_title('1/C$^2$ - V Characteristics')
ax2.legend()
ax2.grid(True)

ax3.set_xlabel('Voltage (V)')
ax3.set_ylabel(r'Resistance ($\Omega$)')
ax3.set_title('R-V Characteristics')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.savefig('all_data_plot.png', dpi=300)
print("Plot saved as all_data_plot.png")

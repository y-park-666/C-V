import os
import numpy as np
import matplotlib.pyplot as plt

def calculate_gain_layer_depletion_voltage(v, c, region1_range=(-25, -23), region2_range=(-23, -20), plot_title="C-V Measurement: Gain Layer Depletion Voltage"):
    """
    Calculates the gain layer depletion voltage from a C-V measurement curve by finding 
    the intersection of two tangent lines.
    
    Args:
        v (array-like): Voltage array.
        c (array-like): Capacitance array.
        region1_range (tuple): (min_voltage, max_voltage) for Region 1 (before inflection).
        region2_range (tuple): (min_voltage, max_voltage) for Region 2 (after inflection).
        plot_title (str): Title for the plot.
        
    Returns:
        float: The calculated gain layer depletion voltage.
    """
    v = np.array(v)
    c = np.array(c)
    
    # Filter for Region 1
    mask1 = (v >= region1_range[0]) & (v <= region1_range[1])
    v1 = v[mask1]
    c1 = c[mask1]
    
    # Filter for Region 2
    mask2 = (v >= region2_range[0]) & (v <= region2_range[1])
    v2 = v[mask2]
    c2 = c[mask2]
    
    if len(v1) < 2 or len(v2) < 2:
        raise ValueError("Not enough data points in the specified voltage regions to perform a linear fit.")
    
    # Perform linear fits
    slope1, intercept1 = np.polyfit(v1, c1, 1)
    slope2, intercept2 = np.polyfit(v2, c2, 1)
    
    # Calculate intersection point (V_GL, C_GL)
    # slope1 * V_GL + intercept1 = slope2 * V_GL + intercept2
    # V_GL * (slope1 - slope2) = intercept2 - intercept1
    if slope1 == slope2:
        raise ValueError("The two tangent lines are exactly parallel; no intersection can be found.")
        
    v_gl = (intercept2 - intercept1) / (slope1 - slope2)
    c_gl = slope1 * v_gl + intercept1
    
    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Original curve (zooming in around the region of interest for clarity)
    plot_mask = (v >= region1_range[0] - 5) & (v <= region2_range[1] + 5)
    plt.plot(v[plot_mask], c[plot_mask], 'o-', label='C-V Data curve', color='black', markersize=3)
    
    # Data points used for fits
    plt.plot(v1, c1, 'o', color='blue', label=f'Region 1 Data {region1_range} V')
    plt.plot(v2, c2, 'o', color='red', label=f'Region 2 Data {region2_range} V')
    
    # Fitted tangent lines over a slightly extended range to show intersection clearly
    v_fit_range = np.linspace(region1_range[0] - 2, region2_range[1] + 2, 100)
    plt.plot(v_fit_range, slope1 * v_fit_range + intercept1, '--', color='blue', label='Tangent 1')
    plt.plot(v_fit_range, slope2 * v_fit_range + intercept2, '--', color='red', label='Tangent 2')
    
    # Intersection Point
    plt.plot(v_gl, c_gl, 'X', color='green', markersize=10, 
             label=f'Intersection $V_{{GL}}$ = {v_gl:.2f} V')
             
    plt.xlabel('Voltage (V)')
    plt.ylabel('Capacitance (F)')
    plt.title(plot_title)
    plt.legend()
    plt.grid(True)
    
    output_filename = "gain_layer_depletion.png"
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300)
    print(f"Plot saved as {output_filename}")
    
    return v_gl

if __name__ == '__main__':
    # Test on one of the provided files
    data_dir = r"c:\Users\pyoun\OneDrive\Documents\cms\Test\KOMAC_202511\KOMAC_202511\C-V\2025-10-31_UFSD-K2_W3_2x2"
    os.chdir(data_dir)
    
    sample_file = "CV_LCR+PAU_UFSD-K2_W3_2x2_2025-10-31_1000Hz_pad1_0.txt"
    if os.path.exists(sample_file):
        data = np.loadtxt(sample_file, skiprows=1)
        v = data[:, 0]
        c = data[:, 1]
        
        # Filter for purely forward sweep to prevent ambiguity
        min_idx = np.argmin(v)
        v_forward = v[:min_idx+1]
        c_forward = c[:min_idx+1]
        
        # Adjustable ranges depending on user input and inflection point
        region1 = (-25, -23)
        region2 = (-23, -20)
        
        try:
            vgl = calculate_gain_layer_depletion_voltage(
                v_forward, c_forward, 
                region1_range=region1, 
                region2_range=region2,
                plot_title=f"Gain Layer Depletion Voltage: {sample_file.replace('.txt', '')}"
            )
            print(f"\nGain layer depletion voltage approx {vgl:.2f} V")
        except Exception as e:
            print(f"Error calculating V_GL: {e}")
    else:
        print(f"Data file '{sample_file}' not found in the directory.")

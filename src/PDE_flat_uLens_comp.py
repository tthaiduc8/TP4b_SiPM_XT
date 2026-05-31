import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import mplhep as hep
hep.style.use("LHCb2")

def plt_format_LHCb(name, y_name, x_name):
    plt.title(name, fontsize=22, weight="bold")
    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)
    plt.ylabel(y_name, fontsize=16)
    plt.xlabel(x_name, fontsize=16)
    plt.legend(fontsize=14, fancybox=True)
    plt.grid(which='major', color='k', linestyle='-', linewidth=1.0, alpha=0.3)


module_idx = "004"
wafer = "W3"
ch = "ch54"
target_wavelengths = [400, 450, 500, 550, 600, 650, 700]

overvoltages = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

data_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/FBK/"
output_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/comparison/"
os.makedirs(output_dir, exist_ok=True)
enhancement_data = {lam: [] for lam in target_wavelengths}
valid_ovs = []


for ov in overvoltages:
    print("Processing ov:", ov)
    ov_str = str(ov).replace('.', '_') if ov % 1 != 0 else f"{int(ov)}_0"
    
    flat_file = os.path.join(data_dir, f"FBK_{wafer}_42um_{module_idx}_Flat_tp4b_{ch}_PDE_OV_{ov_str}V.csv")
    ulens_file = os.path.join(data_dir, f"FBK_{wafer}_42um_{module_idx}_tp4b_{ch}_PDE_OV_{ov_str}V.csv")
    #ulens_file = os.path.join(data_dir, f"FBK_{wafer}_42um_{module_idx}_tp4b_ch38_PDE_OV_{ov_str}V.csv")
    
    if not (os.path.exists(flat_file) and os.path.exists(ulens_file)):
        continue
    
    valid_ovs.append(ov)
    df_flat = pd.read_csv(flat_file)
    df_ulens = pd.read_csv(ulens_file)
    
    for lam in target_wavelengths:
        flat_pde = df_flat.loc[df_flat['Wavelength_nm'] == lam, 'PDE_%'].values[0]
        print(f"{lam}nm: PDE_Flat = {flat_pde}")
        ulens_pde = df_ulens.loc[df_ulens['Wavelength_nm'] == lam, 'PDE_%'].values[0]
        print(f"{lam}nm: PDE_uLEns = {ulens_pde}")
        
        ratio = ((ulens_pde - flat_pde) / flat_pde) * 100
        print("Enhancement = ", ratio)
        enhancement_data[lam].append(ratio)

plt.figure(figsize=(10, 10))

for lam, ratios in enhancement_data.items():
    if len(ratios) == len(valid_ovs):
        plt.plot(valid_ovs, ratios, '-o',
                 markersize=8,
                 linewidth=2,
                 label=f"{lam} nm")

plt_format_LHCb(
    "Microlens PDE Enhancement",
    "(PDE_uLens − PDE_Flat) / PDE_Flat [%]",
    "Overvoltage [V]"
)
plt.legend(loc= "upper left",fontsize = 16, frameon=True)
#plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=True, fancybox = True, shadow= True)
plt.tight_layout()

plot_path = os.path.join(
    output_dir,
    f"Microlens_Enhancement_{wafer}_{ch}.pdf"
)

plt.savefig(plot_path, bbox_inches='tight')
plt.close()

print(f"Done! Plot saved directly to: {plot_path}")
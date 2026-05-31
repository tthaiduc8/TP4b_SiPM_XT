import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import re
from matplotlib.backends.backend_pdf import PdfPages
import mplhep as hep
hep.style.use("LHCb2")

def plt_format_LHCb(name, y_name, x_name):
    plt.title(name, fontsize=25, weight="bold")
    plt.yticks(fontsize=18)
    plt.xticks(fontsize=18)
    plt.ylabel(y_name, fontsize=22)
    plt.xlabel(x_name, fontsize=22)
    ax = plt.gca()
    ax.yaxis.offsetText.set_fontsize(18)
    plt.legend(fontsize=12, fancybox=True, loc="best")
    plt.grid(which='major', color='k', linestyle='-', linewidth=1.0, alpha=0.5)
    plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth=0.5, alpha=0.3)

# if comparing flat and microlens, flat file should be lens1="Flat" otherwise logic error in the rest of the code

module_idx1 = "002"
wafer1 = "W8"
ch1 = "ch54"
lens1 = "uLens"


module_idx2 = "002"
wafer2 = "W8"
ch2 = "ch22"
lens2 = "uLens"

output_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/comparison/"
os.makedirs(output_dir, exist_ok=True)
pdf_path = os.path.join(
    output_dir,
    f"PDE_comparison_{wafer1}_{ch1}_{lens1}VS_{wafer2}_{ch2}_{lens2}.pdf"
)
#################################################
##### FULL PDE COMPARISON RESIDUAL PLOTS ########
#################################################


data_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/FBK/"

PDE_full1= os.path.join(data_dir, f"FBKD_{wafer1}_42um_{module_idx1}_{lens1}_tp4b_{ch1}_PDE_full.csv")
#PDE_full1= os.path.join(data_dir, f"FBK_{wafer1}_42um_{module_idx1}_{lens1}_tp4b_{ch1}_PDE_full.csv")
PDE_full2= os.path.join(data_dir, f"FBKD_{wafer2}_42um_{module_idx2}_{lens2}_tp4b_{ch2}_PDE_full.csv")
#PDE_full2= os.path.join(data_dir, f"FBK_{wafer2}_42um_{module_idx2}_tp4b_{ch2}_PDE_full.csv")


df1 = pd.read_csv(PDE_full1)
df2 = pd.read_csv(PDE_full2)


print(df1.shape)
print(df2.shape)

wavelengths = df1.columns[2:].astype(float)
lambda_400above = df1.columns[16:].astype(float)
mask_400 = wavelengths >= 400.0
target_wavelengths = [400, 450, 500, 550, 600, 650, 700]

OV = df1.iloc[:, 0].to_numpy()
PDE_res = {}
mean_PDE = {}
mean_PDE_above400 = {}
std_PDE = {}
std_PDE_above400 = {}
for i, OVp in enumerate(OV):
    PDE_f1 = df1.iloc[i, 2:].to_numpy()
    PDE_f2 = df2.iloc[i, 2:].to_numpy()
    PDE_f1_above400 = df1.iloc[i, 6:].to_numpy()
    PDE_f2_above400 = df2.iloc[i, 6:].to_numpy()
    PDE_residual_OVP = PDE_f1 - PDE_f2
    PDE_residual_OVP_above400 = PDE_f1_above400 - PDE_f2_above400
    PDE_res[OVp] = PDE_residual_OVP    
    mean_PDE[OVp] = PDE_residual_OVP.mean()    
    mean_PDE_above400[OVp] = PDE_residual_OVP_above400.mean()
    std_PDE[OVp] = PDE_residual_OVP.std()
    std_PDE_above400[OVp] = PDE_residual_OVP_above400.std()


mean_PDE_values = [mean_PDE[OVp] for OVp in OV]
mean_PDE_values_400 = [mean_PDE_above400[OVp] for OVp in OV]

if ("Flat" in lens1) or ("Flat" in lens2):
    PDE_flat = df1.iloc[:, 2:].to_numpy() 
    PDE_ulens = df2.iloc[:, 2:].to_numpy()
    residual_flat_ulens = (PDE_ulens - PDE_flat) / PDE_flat * 100
    std = np.std(residual_flat_ulens)




av_PDE_file1 = os.path.join(data_dir, f"FBKD_{wafer1}_42um_{module_idx1}_{lens1}_tp4b_{ch1}_PDE_interpolated_avg.csv")
av_PDE_file2 = os.path.join(data_dir, f"FBKD_{wafer2}_42um_{module_idx2}_{lens2}_tp4b_{ch2}_PDE_interpolated_avg.csv")
#av_PDE_file2 = os.path.join(data_dir, f"FBKD_{wafer2}_42um_{module_idx2}_tp4b_{ch2}_PDE_interpolated_avg.csv")

df_file1 = pd.read_csv(av_PDE_file1)
df_file2 = pd.read_csv(av_PDE_file2)

av_PDE_file1 = df_file1.iloc[:,2].to_numpy()
av_PDE_file2 = df_file2.iloc[:,2].to_numpy()

x = av_PDE_file1.flatten()
y = av_PDE_file2.flatten()

x_err = []
y_err = []

for i in range(len(OV)):

    pde1 = df1.iloc[i, 2:].to_numpy(dtype=float)
    pde2 = df2.iloc[i, 2:].to_numpy(dtype=float)

    x_err.append(pde1.std())
    y_err.append(pde2.std())

x_err = np.array(x_err)
y_err = np.array(y_err)


#######################
### PDF SAVING PLOT ###
#######################

with PdfPages(pdf_path) as pdf:

    #################################################
    ##### FULL PDE COMPARISON RESIDUAL PLOTS ########
    #################################################

    plt.figure(figsize=(10, 10))

    for OVp, res in PDE_res.items():
        plt.plot(
            wavelengths,
            res,
            "-o",
            markersize = 8,
            label=f"OVP={OVp}"
        )

    plt.axhline(0, color="k", ls="--")

    plt_format_LHCb(
        f"$\\lambda$ vs Residual PDE {wafer1}{ch1}_{lens1} − {wafer2}{ch2}_{lens2}",
        "Residual PDE",
        "Wavelength (nm)"
    )


    pdf.savefig(bbox_inches='tight')
    plt.close()


    ########################################
    ##### OVERVOLTAGE MEAN RESIDUAL ########
    ########################################

    mean_PDE_values = [mean_PDE[OVp] for OVp in OV]
    mean_PDE_values_400 = [mean_PDE_above400[OVp] for OVp in OV]

    std_PDE_values = [std_PDE[OVp] for OVp in OV]
    std_PDE_values_400 = [std_PDE_above400[OVp] for OVp in OV]

    plt.figure(figsize=(10, 10))

    plt.errorbar(
        OV,
        mean_PDE_values,
        yerr=std_PDE_values,
        fmt='-o',
        capsize=5,
        label=r"$\lambda$ full scan"
    )

    plt.errorbar(
        OV,
        mean_PDE_values_400,
        yerr=std_PDE_values_400,
        fmt='-o',
        capsize=5,
        label=r"$\lambda \geq 450$ nm"
    )

    plt_format_LHCb(
        f"$\Delta$V vs Residual PDE {wafer1}{ch1}_{lens1} − {wafer2}{ch2}_{lens2}",
        "Residual PDE",
        "$\Delta$V"
    )

    pdf.savefig(bbox_inches='tight')
    plt.close()


    ###################################
    ##### AVERAGE PDE COMPARISON ######
    ###################################

    plt.figure(figsize=(10, 10))

    plt.errorbar(
    x,
    y,
    #xerr=x_err,
    #yerr=y_err,
    fmt='o',
    capsize=4,
    alpha=0.8
)

    lims = [
        min(x.min(), y.min()),
        max(x.max(), y.max())
    ]

    plt.plot(lims, lims, 'k--', label="Equal PDE")

    plt_format_LHCb(
        f"Comparison of average PDE {wafer1}_{ch1}_{lens1} VS {wafer2}_{ch2}_{lens2}",
        f"Average PDE {wafer1}_{ch1}_{lens1}",
        f"Average PDE {wafer2}_{ch2}_{lens2}"
    )

    pdf.savefig(bbox_inches='tight')
    plt.close()

    # ── FLAT/ULENS PLOT ─────────────────────────────────────────
    if ("Flat" in lens1) or ("Flat" in lens2):
        plt.figure(figsize=(14, 8))

        for lam in target_wavelengths:
            col_mask = (wavelengths == lam)
            if not col_mask.any():
                continue
            j = np.where(col_mask)[0][0] 
            print(j)
            plt.plot(OV, residual_flat_ulens[:, j], '-o', label=f"{lam:.0f} nm")

        plt_format_LHCb(
            "PDE increase from microlens enhancement",
            "(PDE_uLens − PDE_flat) / PDE_flat [%]",
            "Overvoltage [V]"
        )
        plt.subplots_adjust(right=0.72)
        plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=True)
        pdf.savefig(bbox_inches='tight')
        plt.close()

print(f"Saved PDF report to: {pdf_path}")
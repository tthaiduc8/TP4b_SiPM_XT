import csv
import os
import sys
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from my_functions import get_checked_cfg
import mplhep as hep
hep.style.use("LHCb2")
from scipy.interpolate import interp1d

# =============================================================================
# Configuration — edit these paths
# =============================================================================
RESPONSIVITY_FILE = r"/Users/tiph/Documents/EPFL/M2/TPivb/responsivity-without-att-extended_all_Lambda.txt"
OUTPUT_DIR = r"/Users/tiph/Documents/EPFL/M2/TPivb/Data_takenbyJudy/Plots/comparison/"

RUN_DIRS = {
    "W3": "/Users/tiph/Documents/EPFL/M2/TPivb/Data_takenbyJudy/FBKD_W3_42um_001_uLens_tp4b/04-03-2026_13-01-11",
    "W8": "/Users/tiph/Documents/EPFL/M2/TPivb/Data_takenbyJudy/FBKD_W8_42um_002_uLens_tp4b/03-03-2026_12-53-12",
}

OV_POINTS = np.arange(1, 9, 1)   # ΔV = 1 to 8 V

# =============================================================================
# Helper: compute Data_PDE for one run folder (mirrors the analysis script)
# =============================================================================
def compute_PDE(run_dir):
    home = os.getcwd()
    os.chdir(run_dir)

    cfg = get_checked_cfg("configfile.txt")
    FileName = cfg.FileName
    PXsizes  = FileName.split('_')[2][:2]
    Lmin, Lmax, Lpts = cfg.Lmin, cfg.Lmax, cfg.Lpts
    Vmin, Vmax, Vpts = cfg.Vmin, cfg.Vmax, cfg.Vpts
    SiPM_ch  = cfg.SiPM_ch
    SiPM_mp  = cfg.SiPM_mp

    Lambda = np.linspace(Lmin, Lmax, Lpts)
    Vbias  = np.linspace(Vmin, Vmax, Vpts)

    # --- geometry ---
    t_window = 1e4
    e        = 1.602e-19
    PD_area  = math.pi * 5**2
    channel_width  = 0.230 if PXsizes[0] == "60" else 0.2502
    if   PXsizes[0] == "16": channel_height = 3.0048
    elif PXsizes[0] == "31": channel_height = 1.6589
    elif PXsizes[0] == "42": channel_height = 1.6276
    else:                    channel_height = 1.625
    Area = PD_area / (channel_width * channel_height)

    # --- DARK ---
    columns = defaultdict(list)
    with open(f"{FileName}_{SiPM_ch}_DARK.csv") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                columns[k].append(v)

    Vdark, Idark, Sdark, Ddark, Adark = [], [], [], [], []
    for i_v, v in enumerate(Vbias):
        Vdark.append(np.asarray(columns['Voltage [V]'],    float)[i_v])
        Adark.append(np.asarray(columns['Amplitude [V]'],  float)[i_v])
        Idark.append(np.asarray(columns['DarkCurrent [A]'],float)[i_v])
        Sdark.append(np.asarray(columns['SingleRate [Hz]'],float)[i_v])
        Ddark.append(np.asarray(columns['DoubleRate [Hz]'],float)[i_v])

    # --- Vbd from Gain method (computed after light scans below) ---
    # first pass: raw PDE grid
    data_S   = np.zeros((len(Vbias), len(Lambda)))
    data_D   = np.zeros((len(Vbias), len(Lambda)))
    data_I   = np.zeros((len(Vbias), len(Lambda)))
    data_PDE = np.zeros((len(Vbias), len(Lambda)))
    data_G   = np.zeros((len(Vbias), len(Lambda)))

    # --- responsivity ---
    Iresp_data = np.loadtxt(RESPONSIVITY_FILE)
    responsivity_dict = {row[0]: row[1] for row in Iresp_data}

    # --- reference PD ---
    columns2 = defaultdict(list)
    with open(f"{FileName}_{SiPM_ch}_PD.csv") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                columns2[k].append(v)
    Iref = []
    for i_l, l in enumerate(Lambda):
        I = np.asarray(columns2['PhotoCurrent [A]'], float)[i_l]
        resp = responsivity_dict.get(l, None)
        Iref.append(I / resp / 1240 * l if resp else 0)

    # --- light scans ---
    for i_v, v in enumerate(Vbias):
        fname = f"{FileName}_{SiPM_ch}_LGHT_{str(v).replace('.','_')}V.csv"
        cols = defaultdict(list)
        with open(fname) as f:
            for row in csv.DictReader(f):
                for k, j in row.items():
                    cols[k].append(j)
        for i_l, l in enumerate(Lambda):
            S = np.asarray(cols['SingleRate [Hz]'],  float)[i_l]
            D = np.asarray(cols['DoubleRate [Hz]'],  float)[i_l]
            I = np.asarray(cols['PhotoCurrent [A]'], float)[i_l]
            data_S[i_v, i_l]   = S - Sdark[i_v]
            data_D[i_v, i_l]   = D - Ddark[i_v]
            data_I[i_v, i_l]   = I - Idark[i_v]
            data_G[i_v, i_l]   = (I - Idark[i_v]) / ((S - Sdark[i_v]) + (D - Ddark[i_v])) / e
            data_PDE[i_v, i_l] = 100 * (S - Sdark[i_v]) / Iref[i_l] * Area * e

    # --- Vbd from gain ---
    Gain = [np.mean(data_G[i_v, :]) for i_v in range(len(Vbias))]
    p    = np.polyfit(Gain, Vbias, 1)
    Vbd  = p[1]
    print(f"  {FileName}: Vbd = {Vbd:.2f} V")

    # --- OV points ---
    Vbd_ref   = round(Vbd)
    Vbias_int = Vbias[Vbias % 1 == 0]
    OVp       = (Vbias_int - Vbd_ref)[:Vpts]
    V_final   = Vbd + OV_POINTS  # interpolate to requested OV_POINTS

    # --- interpolate PDE to fixed OV ---
    Data_PDE = np.zeros((len(OV_POINTS), len(Lambda)))
    for i_l in range(len(Lambda)):
        p = np.polyfit(Vbias, data_PDE[:, i_l], 4)
        Data_PDE[:, i_l] = np.poly1d(p)(V_final)

    os.chdir(home)
    return Lambda, Data_PDE


# =============================================================================
# Main: compute PDE for both wafers and plot
# =============================================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Processing W3...")
Lambda_W3, PDE_W3 = compute_PDE(RUN_DIRS["W3"])
print("Processing W8...")
Lambda_W8, PDE_W8 = compute_PDE(RUN_DIRS["W8"])

# Common lambda values (exact matches only)
Lambda_common = np.intersect1d(Lambda_W3, Lambda_W8)
idx_W3 = np.isin(Lambda_W3, Lambda_common)
idx_W8 = np.isin(Lambda_W8, Lambda_common)


fig = plt.figure(figsize=(10, 10))
for i_v, dv in enumerate(OV_POINTS):
    diff = np.abs(PDE_W3[i_v, idx_W3] - PDE_W8[i_v, idx_W8])
    plt.plot(Lambda_common, diff, '-o', markersize=6, lw=3, label=f"ΔV = {dv:.1f} V")

plt.axhline(y=0, color='k', linestyle='--', linewidth=1.5, alpha=0.5)
plt.xlim(Lambda_common[0] - 10, Lambda_common[-1] + 20)
plt.xlabel("Wavelength [nm]", fontsize=22)
plt.ylabel("|PDE$_{W3}$ - PDE$_{W8}$| [%]", fontsize=22)
plt.title("|PDE difference| W3 vs W8", fontsize=20, fontweight='bold')
plt.legend(fontsize=14, loc='upper right', fancybox=True)
plt.grid(which='major', color='k', linestyle='-', linewidth=1.0, alpha=0.5)
plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth=0.5, alpha=0.3)
plt.tight_layout()

out = os.path.join(OUTPUT_DIR, "W3_W8ch54_PDE_difference.png")
plt.savefig(out, dpi=300, bbox_inches='tight')
print(f"\nPlot saved to: {out}")
plt.show()
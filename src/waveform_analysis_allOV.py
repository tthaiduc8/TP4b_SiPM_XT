
from lecroyutils.data import LecroyScopeData
from lecroyscope import Trace
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import os
from scipy import stats
import csv
import pandas as pd

import mplhep as hep
hep.style.use("LHCb2")

def plt_format_LHCb(name, y_name, x_name):
    plt.title(name, fontsize=25, weight="bold")
    plt.yticks(fontsize=24)
    plt.xticks(fontsize=24)
    plt.ylabel(y_name, fontsize=22)
    plt.xlabel(x_name, fontsize=22)
    ax = plt.gca()
    ax.yaxis.offsetText.set_fontsize(18)
    plt.legend(fontsize=20, fancybox=True)
    plt.grid(which='major', color='k', linestyle='-', linewidth=1.0, alpha=0.5)
    plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth=0.5, alpha=0.3)

channel_osc   = "C1"
chanell_spm   = "ch54"
wavelength    = 450

#module = "FBKD_W3_42um_001_uLens"
module = "FBKD_W8_42um_002_uLens"
#module = "FBKD_W8_31um_001"
dark_file = f"{module}_tp4b_{chanell_spm}_DARK.csv"
dark_timestamp = "03-03-2026_12-53-12"

datafolder_path = f"/Users/tiph/Documents/EPFL/M2/TPivb/data/waveform/{module}_tpivb/"
#datafolder_path = f"/Users/tiph/Documents/EPFL/M2/TPivb/data/waveform/wf_confirmation/"

dark_datafolder_path = f"/Users/tiph/Documents/EPFL/M2/TPivb/data/FBK/W8/{module}_tp4b/{dark_timestamp}/"
#dark_datafolder_path = f"/Users/tiph/Documents/EPFL/M2/TPivb/data/FBK/Dark_wf/{dark_timestamp}/"
dark_df = pd.read_csv(os.path.join(dark_datafolder_path, dark_file))


output_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/waveform/"
os.makedirs(output_dir, exist_ok=True)

#
#Vbd_ref       = 31.46 #W3
Vbd_ref       = 34.57 #W8

light_or_dark = 'D'
# SPE_map = {
#     33: 0.0514501731558994,
#     34: 0.0798768040708637,
#     35: 0.10768323096454,
#     36: 0.136952045819271,
#     37: 0.166343355253957,
#     38: 0.201213883847231,
#     39: 0.224246539100932,
#     40: 0.265436446097738,
# } # from analysis file

#bias_voltages= [37,38,39,40,41,42,43]
bias_voltages = dark_df["Voltage [V]"]
Vbias = np.array(bias_voltages)
print(f"Vbias: {Vbias}")
Vpts = len(bias_voltages)
OVp_arr = Vbias - int(Vbd_ref)
OVp = OVp_arr[:Vpts]
OV_min = 2
OV_max = 8
mask_OV = (OVp >= OV_min) & (OVp <= OV_max)
OVp = OVp[mask_OV]
bias_filtered = Vbias[mask_OV]
print(bias_filtered)
print(OVp)


def analyze_file(Vbias):
    filename = f"{channel_osc}--{module}_{chanell_spm}_{Vbias}_OV_{wavelength}nm--00000.trc"
    #filename = f"{module}_{chanell_spm}_{Vbias}_OV_{wavelength}nm.trc"
    data_path = os.path.join(datafolder_path, filename)


    trace = Trace(data_path)

    header = trace.header
    #print(header)
    data = LecroyScopeData.parse_file(data_path)

    data_y = np.array(data.y)

    Nevent = np.shape(data.y)[1]
    #print(np.shape(data.y))
    Ts = data.Ts

    #amplitude_analysis = SPE_map[Vbias] 
    #amplitude_analysis = dark_df["Amplitude [V]"]
    match = dark_df.loc[
    dark_df["Voltage [V]"] == Vbias,
    "Amplitude [V]"
    ]

    if match.empty:
        raise ValueError(f"No amplitude found for Vbias={Vbias}")

    amplitude_analysis = match.iloc[0]

    max_voltage_event = [np.max(data_y[:, event]) for event in range(Nevent)]

    # Estimate SPE
    estimated_SPE = np.mean([
        amp for amp in max_voltage_event
        if amplitude_analysis - 0.010 <= amp <= amplitude_analysis + 0.01
    ])

    half_amp = 0.75 * estimated_SPE
    DiXT_threshold = 1.17 * estimated_SPE
    DeXT_threshold = 0.85 * estimated_SPE
    time_cut = 1.2

    n_DiXT = 0
    n_DelXT = 0
    n_peaks = 0
    n_primary = 0

    for event in range(Nevent):
        voltage = data_y[:, event]
        peaks = find_peaks(voltage, height=half_amp)[0]

        if len(peaks) == 0:
            continue

        primary_idx = peaks[0]
        n_peaks += len(peaks)
        n_primary += 1

        amp0 = voltage[peaks[0]]
        if amp0 >= DiXT_threshold:
            n_DiXT += 1

        for k in peaks[1:]:
            dt_ns = (k - primary_idx) * Ts * 1e9
            amp = voltage[k]

            if amp < half_amp:
                continue

            if dt_ns <= time_cut:
                if amp >= DiXT_threshold:
                    n_DiXT += 1
<<<<<<< HEAD
            elif dt_ns <= 100:
=======
            elif dt_ns <= 10:
>>>>>>> 059bbcc227d70d3bc4638b9ba946c2c215f4b766
                if amp >= DeXT_threshold:
                    n_DelXT += 1

    P_DiXT = n_DiXT / n_primary if n_primary > 0 else 0
    P_DelXT = n_DelXT / n_primary if n_primary > 0 else 0

    # statistical uncertainties (binomial)
    if n_primary > 0:
        err_DiXT = np.sqrt(P_DiXT * (1 - P_DiXT) / n_primary)
        err_DelXT = np.sqrt(P_DelXT * (1 - P_DelXT) / n_primary)
    else:
        err_DiXT = 0
        err_DelXT = 0

    return P_DiXT*100, err_DiXT*100, P_DelXT*100, err_DelXT*100


P_DiXT_list = []
P_DiXT_err_list = []
P_DelXT_list = []
P_DelXT_err_list = []

for V in bias_filtered:
    V = int(V)
    try:
        P_DiXT, err_DiXT, P_DelXT, err_DelXT = analyze_file(V)
        P_DiXT_list.append(P_DiXT)
        P_DiXT_err_list.append(err_DiXT)
        P_DelXT_list.append(P_DelXT)
        P_DelXT_err_list.append(err_DelXT)

        print(f"V={V} → DiXT={P_DiXT:.3f} ± {err_DiXT:.3f}%, DelXT={P_DelXT:.3f} ± {err_DelXT:.3f}%")

    except Exception as e:
        print(f"Skipping V={V} (error: {e})")
        P_DiXT_list.append(np.nan)
        P_DelXT_list.append(np.nan)
print(P_DiXT_err_list)

plt.figure(figsize=(10,10))
plt.errorbar(OVp, P_DiXT_list, yerr=P_DiXT_err_list,
             fmt='--o', markersize=8, lw=4, capsize=5,
             label="Direct Crosstalk")

plt.errorbar(OVp, P_DelXT_list, yerr=P_DelXT_err_list,
             fmt='--o', markersize=8, lw=4, capsize=5,
             label="Delayed Crosstalk")
plt.xlim(OVp[0]-0.5, OVp[-1]+0.5)
plt.ylim(0, max(P_DiXT_list)*1.3)

plt_format_LHCb(
    f"{module}_{chanell_spm} {dark_timestamp}",
    "Crosstalk Probability [%]",
    "Over-voltage [V]"
)

csv_filename = f"{module}_{chanell_spm}_{wavelength}nm_XT_{dark_timestamp}.csv"
csv_path = os.path.join(output_dir, csv_filename)

with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([
    "Overvoltage_V",
    "Direct_Crosstalk_%", "Direct_Error_%",
    "Delayed_Crosstalk_%", "Delayed_Error_%"
])

    for ov, dixt, edixt, delxt, edelxt in zip(
        OVp, P_DiXT_list, P_DiXT_err_list, P_DelXT_list, P_DelXT_err_list):

        writer.writerow([ov, dixt, edixt, delxt, edelxt])

print(f"Saved data to: {csv_path}")

plot_filename = f"{module}_{chanell_spm}_{wavelength}nm_XT_{dark_timestamp}.png"
plot_path = os.path.join(output_dir, plot_filename)

<<<<<<< HEAD
#plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.show()
=======
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
>>>>>>> 059bbcc227d70d3bc4638b9ba946c2c215f4b766
print(f"Saved plot to: {plot_path}")


#!/usr/bin/env python
# coding: utf-8

from lecroyutils.data import LecroyScopeData
from lecroyscope import Trace
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import os
from scipy import stats


###########################
channel_osc   = "C1"
chanell_spm   = "ch22"
wavelength    = 450
Vbias         = 36
light_or_dark = 'D'
#amplitude_analysis = 0.1199 # V 
amplitude_analysis = 0.058243
###########################

#filename      = f"{channel_osc}--FBKD_W8_42um_002_uLens_{chanell_spm}_{Vbias}_OV_{wavelength}nm--00000.trc"
#filename = "C1--FBKD_W8_42um_002_uLens_ch22_36_OV_450nm--00000.trc"
filename = "FBK_W8_42um_002_uLens_ch22_36_OV_450nm.trc"
#filename  = "FBKD_W8_31um_001_ch22_40_OV_450nm.trc"

datafolder_path = "/Users/tiph/Documents/EPFL/M2/TPivb/data/waveform/wf_confirmation/"
#datafolder_path = "/Users/tiph/Documents/EPFL/M2/TPivb/data/waveform/FBKD_W8_42um_002_uLens_tpivb/"
#datafolder_path = "/Users/tiph/Documents/EPFL/M2/TPivb/data/external/"
data_path     = os.path.join(datafolder_path, filename)

trace  = Trace(data_path)
header = trace.header
print(header)
gain            = header.vertical_gain
vertical_offset = header.vertical_offset

data           = LecroyScopeData.parse_file(data_path)
num_subsamples = data.subarray_count
Nevent         = np.shape(data.y)[1]
Ts             = data.Ts
data_y = np.array(data.y)
print('Number of events:     ', Nevent) # number of segments
print("Number subsamples:", num_subsamples)
print("len(data.y)", len(data.y))
print('Number of points in a segment: ',np.shape(data.y)[0] )
print('Ts: ', Ts)
print('shape data y ', np.shape(data.y))
print('shape data x: ', np.shape(data.x))
#print('data y ', data.y)

max_voltage_event = [np.max(data_y[:, event]) for event in range(Nevent)]
print(f"Min  max-voltage across events      : {np.min(max_voltage_event):.5f} V")
print(f"Max  max-voltage across events      : {np.max(max_voltage_event):.5f} V")
print(f"Mean max-voltage across events      : {np.mean(max_voltage_event):.5f} V")
print(f"First 10 values: {[f'{v:.5f}' for v in max_voltage_event[:10]]}")

estimated_SPE = np.mean([amp for amp in max_voltage_event if amplitude_analysis - 0.010 <= amp <= amplitude_analysis + 0.01])
print(f'Estimated SPE from analysis prior {estimated_SPE}')
n_above2SPE = len([n for n in max_voltage_event if n >= 1.9*estimated_SPE])
print("Count of pulse above 2SPE: ", n_above2SPE )

######## Thresholds ######################## 
half_amp= 0.5 * estimated_SPE   
DiXT_threshold = 1.17 *estimated_SPE
DeXT_threshold = 0.85*estimated_SPE
time_cut = 1.2 #ns
   

### Storing variables #####
n_DiXT      = 0
n_DelXT     = 0
n_peaks = 0
n_primary = 0
DiXT_times  = []
DelXT_times = []
example_1PE   = None
example_DiXT  = None
example_DelXT = None

for event in range(Nevent):
    voltage = data_y[:, event]
    peaks = find_peaks(voltage,height=half_amp)[0]

    if len(peaks) == 0:
        continue

    primary_idx = peaks[0]## x axis/position/idx
    primary_time = primary_idx * Ts * 1e9 
    n_peaks += len(peaks)  
    if len(peaks) > 0:
        n_primary +=1
        if example_1PE is None:
            example_1PE = event 

    amp0 = voltage[peaks[0]]
    if amp0 >= DiXT_threshold:
        n_DiXT += 1
        DiXT_times.append(primary_time)
        if example_DiXT is None:
            example_DiXT = event 

    for k in peaks[1:]: #next peak after trigger
        dt_ns = (k - primary_idx) * Ts * 1e9
        amp = voltage[k]

        if amp < half_amp:
            continue                       

        if dt_ns<= time_cut: #if dt is less than 1000ps
            if amp >= DiXT_threshold:
                n_DiXT += 1
                DiXT_times.append(dt_ns)
                if example_DiXT is None:
                    example_DiXT = event 

        elif time_cut < dt_ns <= 100: # more than 1ns less than 10ns
            if amp >= DeXT_threshold:
                n_DelXT += 1
                DelXT_times.append(dt_ns)
                if example_DelXT is None:
                    example_DelXT = event 

# ── Probabilities ─────────────────────────────────────────────────────────────
P_DiXT  = n_DiXT  / n_peaks
P_DiXT_primary = n_DiXT  / n_primary
P_DelXT = n_DelXT / n_peaks
P_DelXT_primary = n_DelXT  / n_primary

print(f"Total pulses : {n_peaks}")
print(f"Total primary pulses : {n_primary}")

#print(f"DiXT  : {n_DiXT}  → P_DiXT  = {P_DiXT*100:.2f}%")
#print(f"DelXT : {n_DelXT} → P_DelXT = {P_DelXT*100:.2f}%")
print(f"DiXT  : {n_DiXT}  → P_DiXT_primary  = {P_DiXT_primary*100:.2f}%")
print(f"DelXT : {n_DelXT} → P_DelXT_primary = {P_DelXT_primary*100:.2f}%")


# if len(DiXT_times) > 0:
#     print(f"\nMean DiXT time: {np.mean(DiXT_times):.2f} ns,  Std: {np.std(DiXT_times):.2f} ns")
# else:
#     print("\nNo DiXT events found.")

# if len(DelXT_times) > 0:
#     print(f"\nMean DelXT time: {np.mean(DelXT_times):.2f} ns,  Std: {np.std(DelXT_times):.2f} ns")
# else:
#     print("\nNo DelXT events found.")

# ── Figure 1: Amplitude spectra ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, yscale in zip(axes, ['linear', 'log']):
    ax.hist(max_voltage_event, bins=200, color='steelblue')
    #ax.axvspan(lower_bound, upper_bound, color='red', alpha=0.5)
    ax.axvline(estimated_SPE,       color='green',  linestyle='-',  label=f'1-SPE fit ({estimated_SPE:.2e} V)')
    ax.axvline(half_amp,color='orange', linestyle='--', label=f'0.5×SPE floor ({half_amp:.2e} V)')
    ax.axvline(2 * estimated_SPE,   color='purple', linestyle=':',  label=f'Expected 2-SPE ({2*estimated_SPE:.2e} V)')
    ax.set_yscale(yscale)
    ax.set_xlabel("Amplitude (V)")
    ax.set_ylabel("Counts" if yscale == 'linear' else "Counts (log)")
    ax.set_title(f"Amplitude spectrum — {yscale}")
    ax.legend(fontsize=8)
plt.tight_layout()

# ── Figure 2: Event classification ───────────────────────────────────────────
plt.figure(figsize=(7, 5))
labels = ["Normal", "DiXT", "DelXT"]
n_normal = n_peaks- n_DiXT - n_DelXT
counts = [n_normal, n_DiXT, n_DelXT]
bars   = plt.bar(labels, counts, color=["steelblue", "tomato", "orange"])
plt.ylabel("Counts")
plt.title(f"Event classification  |  P_DiXT={P_DiXT*100:.1f}%  P_DelXT={P_DelXT*100:.1f}%")
for bar, v in zip(bars, counts):
    plt.text(bar.get_x() + bar.get_width()/2, v + max(counts)*0.01,
             str(v), ha='center', fontweight='bold')
plt.tight_layout()

# ── Figure 3: DiXT and DelXT timing distributions ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
if len(DiXT_times) > 0:
    axes[0].hist(DiXT_times, bins=30, color='tomato')
    axes[0].set_xlabel("Time after primary peak (ns)")
    axes[0].set_ylabel("Counts")
    axes[0].set_title(f"DiXT timing  (N={len(DiXT_times)})")
else:
    axes[0].text(0.5, 0.5, "No DiXT events", ha='center', va='center',
                 transform=axes[0].transAxes)
    axes[0].set_title("DiXT timing")

if len(DelXT_times) > 0:
    axes[1].hist(DelXT_times, bins=30, color='orange')
    axes[1].set_xlabel("Time after primary peak (ns)")
    axes[1].set_ylabel("Counts")
    axes[1].set_title(f"DelXT timing  (N={len(DelXT_times)})")
else:
    axes[1].text(0.5, 0.5, "No DelXT events", ha='center', va='center',
                 transform=axes[1].transAxes)
    axes[1].set_title("DelXT timing")

# # ── Figure 4: Waveform Inspection (FIXED) ─────────────────────────────────────
# n_to_show = 10
# indices = np.random.choice(Nevent, n_to_show, replace=False)

# fig, axes = plt.subplots(n_to_show/2, 3, figsize=(12, 3 * n_to_show))
# if n_to_show == 1:
#     axes = [axes]

# for i, event in enumerate(indices):
#     ax = axes[i]
#     voltage = data_y[:, event]
#     time_ns = np.arange(len(voltage)) * Ts * 1e9   # local time axis per event

#     peaks, _ = find_peaks(voltage, height=half_amp)

#     ax.plot(time_ns, voltage, lw=1, alpha=0.8, color='steelblue', label=f'Event {event}')

#     if len(peaks) > 0:
#         ax.plot(time_ns[peaks], voltage[peaks], 'x', color='red',
#                 markersize=8, markeredgewidth=2, label=f'{len(peaks)} peak(s)')

#     ax.axhline(half_amp,        linestyle='--', color='orange', alpha=0.8, label=f'0.5×SPE ({half_amp:.4f} V)')
#     ax.axhline(DiXT_threshold,  linestyle='--', color='cyan',   alpha=0.8, label=f'DiXT thr ({DiXT_threshold:.4f} V)')
#     ax.axhline(DeXT_threshold,  linestyle='--', color='pink',   alpha=0.8, label=f'DelXT thr ({DeXT_threshold:.4f} V)')
#     ax.axhline(estimated_SPE,   linestyle='-',  color='green',  alpha=0.6, label=f'1-SPE ({estimated_SPE:.4f} V)')

#     ax.set_ylabel("Voltage (V)")
#     ax.set_title(f"Event {event}  |  max = {max_voltage_event[event]:.5f} V  |  {len(peaks)} peak(s) detected")
#     ax.legend(fontsize=7, loc='upper right')
#     ax.grid(alpha=0.3)

# axes[-1].set_xlabel("Time (ns)")
# plt.suptitle("Waveform inspection", fontsize=12, y=1.01)
# plt.tight_layout()
# plt.show()

# ── Figure 4: Waveform Inspection — 1 PE | DiXT | DelXT ───────────────────────
event_map = {
    '1 PE'  : example_1PE,
    'DiXT'  : example_DiXT,
    'DelXT' : example_DelXT,
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

for ax, (label, event) in zip(axes, event_map.items()):

    if event is None:
        ax.text(0.5, 0.5, f'No {label} event found',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
        ax.set_title(label, fontsize=10)
        continue

    voltage    = data_y[:, event]
    voltage_PE = voltage / estimated_SPE
    time_ns    = np.arange(len(voltage)) * Ts * 1e9
    peaks, _   = find_peaks(voltage, height=half_amp)

    ax.plot(time_ns, voltage_PE, lw=1, color='steelblue')
    if len(peaks) > 0:
        ax.plot(time_ns[peaks], voltage[peaks] / estimated_SPE,
                'rx', markersize=6, markeredgewidth=1.5)

    #ax.axhline(0.5,                                ls='--', lw=0.9, color='orange',  label='0.5 PE')
    #ax.axhline(1.0,                                ls='-',  lw=0.9, color='green',   label='1 PE')
    ax.axhline(DiXT_threshold  / estimated_SPE,    ls='--', lw=0.9, color='cyan',    label=f'DiXT thr ({DiXT_threshold/estimated_SPE:.2f} PE)')
    ax.axhline(DeXT_threshold  / estimated_SPE,    ls='--', lw=0.9, color='magenta', label=f'DelXT thr ({DeXT_threshold/estimated_SPE:.2f} PE)')

    ax.set_xlim(0, 900)
    ymin = min(voltage_PE.min(), 0)
    ymax = max(voltage_PE.max(), 1.5)
    #ax.set_ylim(ymin - 0.2, ymax + 0.3)
    ax.set_ylim(-0.5, 1.75)
    ax.set_title(f'{label}  (evt {event})', fontsize=10)
    ax.set_xlabel('Time (ns)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=0.25)

axes[0].set_ylabel('Amplitude (PE)', fontsize=9)
fig.suptitle('Waveform inspection — 1 PE  |  DiXT  |  DelXT', fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("waveform_inspection.pdf", dpi=300, bbox_inches='tight')
plt.show()

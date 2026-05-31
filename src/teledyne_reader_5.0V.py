#!/usr/bin/env python
# coding: utf-8


from lecroyutils.data import LecroyScopeData
from lecroyscope import Trace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.mlab as mlab
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import pickle
import os

n=1
name = []

###########################
N_files = 49
channel = "C1"
Vbias = 5.0
half_of_amplitude = 0.03
light_or_dark = 'L'
###########################

step = 1000
file0 = 20

for i in range(N_files):
    n = i + file0
    name.append(f"{channel}--{Vbias}V--{light_or_dark}--{n+1}.trc")
    # name.append(f"{channel}--{Vbias}V--{n+1}.trc")


plt.figure(figsize=(8, 6))
distance = []
position = []
NoiseCount = 0
filter = []
dofilter = False

file_path = name[0][0:-7] +'.csv'

ind = 0
ind_n = -1

subsample_ids = []
peak_positions = []
peak_amplitudes = []
peak_distances = []


for n in name:
    ind_n += 1
    print(n)
    data = LecroyScopeData.parse_file(n)

    num_subsamples = data.subarray_count
    Nevent = len(data.y)
    Ts = data.Ts
    print('Number of subsamples:  ',num_subsamples)
    print('Number of events:  ',Nevent)
    print('Ts: ', Ts)

    for j in range(num_subsamples):
        if dofilter == True:
            ff = filter[ind]
            ind +=1
        else:
            ff = False
        noise = False
        Data = []
        DataX = []
        if j%step == 0:
            if j > 0:
                print(j)
        ts = 0
        for i in range(Nevent):
            # value  = data.y[i][j]
            value  = data.y[i]
            """if value < -0.05 or ff:
                noise = True
                NoiseCount += 1
                print(j, NoiseCount, '!!!!!!!!!!!!!!! noise !!!!!!!!!!!!!!')
                break """
            Data.append(value)
            DataX.append(ts)
            ts = ts + Ts
        if noise == False:
            peaks = find_peaks(Data, height = half_of_amplitude)[0] # use algorithm to find an array of an array of the indices of the peaks
            Data_np = np.array(Data)  # Convert list to NumPy array
            if len(peaks) > 1:
                if dofilter == False:
                    filter.append(False)
                ref = peaks[0]
                subsample_ids.append((j+1)+3000*(ind_n))
                peak_positions.append(round(ref * Ts * 1e6, 4))    # en us, con 1 decimal
                peak_amplitudes.append(int(1000*Data_np[ref]))
                peak_distances.append(0)
                for k in peaks[1:]:
                    value = Ts*(k-ref)*1e6
                    if value > 30*1e-3:
                        distance.append(value)
                        position.append(round(k*Ts*1e6,1))
                        subsample_ids.append((j+1)+3000*(ind_n))
                        peak_positions.append(round(k * Ts * 1e6, 4))    # en us, con 1 decimal
                        peak_amplitudes.append(int(1000*Data_np[k]))
                        peak_distances.append(round(value,4))

                    ref = k
                # if j%50 == 0:
                    # plt.plot(DataX,Data)
            else:
                if dofilter == False:
                    filter.append(True)
        else:
            if dofilter == False:
                filter.append(True)
        # plt.plot(DataX,Data)
        # plt.show()

    # Build DataFrame from current iteration data
    current_df = pd.DataFrame({
        'subsample': subsample_ids,
        'peak_time_ns': peak_positions,
        'peak_amplitude': peak_amplitudes,
        'peak_distance': peak_distances
    })
    print(f"Guardando {len(subsample_ids)} eventos en el CSV...")

    # Check if CSV already exists
    if not os.path.isfile(file_path):
        # File does not exist: write with headers
        current_df.to_csv(file_path, mode='w', index=False, header=True)
    else:
        # File exists: append without headers
        current_df.to_csv(file_path, mode='a', index=False, header=False)

    # Clear lists for next iteration
    subsample_ids.clear()
    peak_positions.clear()
    peak_amplitudes.clear()
    peak_distances.clear()
    print(f"Archivo {file_path} guardado correctamente.")


# plt.grid(which='major', color = 'k', linestyle = '-', linewidth = 1.0)
# plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth = 0.5)


# Xmax = Nevent*Ts*1e6

# plt.figure(figsize=(8, 6))
# plt.hist(distance, bins=1250, color='skyblue', edgecolor='black')
# plt.yscale('log')
# plt.yticks(fontsize=20)
# plt.xticks(fontsize=20)
# plt.ylim(1,5e3)
# plt.xlim(0,Xmax)
# plt.xlabel(f'Time  (ns)', fontsize = 20)
# plt.ylabel(f'#Events', fontsize = 20)
# plt.title(f'Distance', fontsize = 25)
# plt.grid(which='major', color = 'k', linestyle = '-', linewidth = 1.0)
# plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth = 0.5)

# plt.figure(figsize=(8, 6))
# plt.hist(position, bins=1250, color='green', edgecolor='blue')
# plt.yscale('log')
# plt.yticks(fontsize=20)
# plt.xticks(fontsize=20)
# plt.ylim(1,5e3)
# plt.xlim(0,Xmax)
# plt.xlabel(f'Time  (ns)', fontsize = 20)
# plt.ylabel(f'#Events', fontsize = 20)
# plt.title(f'Position', fontsize = 25)
# plt.grid(which='major', color = 'k', linestyle = '-', linewidth = 1.0)
# plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth = 0.5)
# plt.show()


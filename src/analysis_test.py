#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SiPM PDE analysis + plotting
============================

Purpose
-------
Post-process one PDE scan run folder and Creates a PDF summary

Inputs
------
Argument: sys.argv[1] = path to a run folder containing:
  <FileName>_<SiPM_ch>_DARK.csv
  <FileName>_<SiPM_ch>_PD.csv
  <FileName>_<SiPM_ch>_LGHT_<bias>V.csv (one per bias)

Also requires:
  configfile.txt inside the run folder (read via get_checked_cfg)
  photodiode responsivity table:
    /FILE_PATH/responsivity-without-att-extended_all_Lambda.txt

Main summary plots
------------------------
- Amplitude_vs_Vbias: Vbd from amplitude-vs-bias linear extrapolation
- Gain_vs_Vbias: Vbd from Gain-vs-bias linear fit (preferred for OV definition)
- PDE_vs_λ: PDE(λ,OV) derived from dark-subtracted single rate and reference photon flux proxy
- PromptCT_vs_OV: CxT proxy: 100 * (DoubleRate / SingleRate)
- refPD-SiPM_response_vs_λ: Dual y-axis plot to confirm the suitable light intensity range for both calibration and detection
- SiPM_relative_response_vs_λ: Single rate relative to the value @ 400nm

"""
import csv
import sys
import os
from collections import defaultdict
import numpy as np
import shutil
import matplotlib.pyplot as plt
import math
from matplotlib.backends.backend_pdf import PdfPages
import pickle
from my_functions import get_checked_cfg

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
    plt.legend(fontsize=20,fancybox=True)
    plt.grid(which='major', color = 'k', linestyle = '-', linewidth = 1.0, alpha=0.5)
    plt.grid(which='minor', color='dimgrey', linestyle='--', linewidth = 0.5, alpha=0.3)


# =============================================================================
# 0) input, paths, and output folders
# =============================================================================
home = os.getcwd()
dofit = False
arg = sys.argv[1]
arg_split = arg.split("/")
savepdf =  arg_split[11]+'.pdf' 

output_dir = r"/Users/tiph/Documents/EPFL/M2/TPivb/output/"
output_folder = os.path.join(output_dir, arg_split[8]) 
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(output_dir, arg_split[8], savepdf)
pp_G = PdfPages(output_path)

# =============================================================================
# 1) Load run configuration (configfile.txt)
# =============================================================================
cfg_dir = sys.argv[1]
os.chdir(cfg_dir)
cfg = get_checked_cfg("./configfile.txt")
FileName = cfg.FileName;
PXsizes = FileName.split('_')[2][:2]

Lmin = cfg.Lmin; Lmax = cfg.Lmax; Lpts = cfg.Lpts; 
Vmin = cfg.Vmin; Vmax = cfg.Vmax; Vpts = cfg.Vpts; 
Temp = cfg.Temp; SiPM_ch = cfg.SiPM_ch;
SiPM_mp = cfg.SiPM_mp; PD_mp = cfg.PD_mp;

print("Analysing detector: ",FileName," ...")

file1 = str(FileName)+ '_'+str(SiPM_ch)+"_DARK"+".csv"
file2 = str(FileName)+ '_'+str(SiPM_ch)+"_PD"+".csv"

columns = defaultdict(list)

# =============================================================================
# 2) Constants and geometry (PD/SiPM area ratio)
# =============================================================================
t_window = 1e4  
e = 1.602E-19	
PD_area = (math.pi*math.pow(5,2))/1.0 
channel_width = 0.2502
channel_height = 1.625

if PXsizes[0]=="16":
    channel_height = 3.0048
elif PXsizes[0]=="31":
    channel_height = 1.6589
elif PXsizes[0]=="42":
    channel_height = 1.6276
else:
    channel_height = 1.625
    
if PXsizes[0]=="60":
    channel_width = 0.230
else:
    channel_width = 0.2502
SiPM_area = channel_width*channel_height 
Area = PD_area/SiPM_area

title = FileName + '_' + SiPM_ch

Vbias = np.linspace(Vmin,Vmax,Vpts)

L_step = (cfg.Lmax - cfg.Lmin) / (cfg.Lpts - 1)
L_offset = int(round((380 - cfg.Lmin) / L_step))
Lmin = 380
Lpts = cfg.Lpts - L_offset          
Lambda = np.linspace(Lmin, Lmax, Lpts)

# =============================================================================
# 3) DARK: load DARK.csv and compute Vbd from amplitude-vs-bias
# =============================================================================
Vdark = []
Idark = []
Adark = []
Sdark = []
Ddark = []

with open(file1) as f:
    reader = csv.DictReader(f) 
    for row in reader: 
        for (k,v) in row.items(): 
            columns[k].append(v) 

vind = -1
for v in Vbias:
    vind = vind + 1
    V = np.asarray(columns['Voltage [V]'],float)
    A = np.asarray(columns['Amplitude [V]'],float)
    I = np.asarray(columns['DarkCurrent [A]'],float)
    S = np.asarray(columns['SingleRate [Hz]'],float)
    D = np.asarray(columns['DoubleRate [Hz]'],float)

    Sdark.append(S[vind])
    Ddark.append(D[vind])
    Idark.append(I[vind])
    Adark.append(A[vind])
    Vdark.append(V[vind])

p = np.polyfit(Vdark[0:-1],Adark[0:-1],1)
p_fn = np.poly1d(p)
Vbd = -p[1]/p[0]
label = '$V_{bd}$ = '+str(round(Vbd,2))+" V"

f0 = plt.figure(0,figsize=(10,10))
plt.plot(Vbd, 0,'sr', label = label)
plt.plot(Vdark,Adark,'ko', markersize=8)
plt.plot([Vmin-1, Vmax+1], p_fn([Vmin-1, Vmax+1]),'--r')

plt.xlim(Vbd-1, Vmax+2)
plt_format_LHCb(title,'Amplitude [V]','Volatage [V]')
plt.ticklabel_format(axis="y", style="sci", scilimits=(0,0)) 

# =============================================================================
# 4) Define overvoltage points OVp used for final plots
# =============================================================================
if FileName[0] == 'F':
   Vbd_ref = round(Vbd)
   Vbias_int = Vbias[Vbias % 1 == 0]    
   OVp_arr = Vbias_int - Vbd_ref
   OVp = OVp_arr[:Vpts]
   OV_min = 2
   OV_max = 8
   mask_OV = (OVp >= OV_min) & (OVp <= OV_max)
   OVp = OVp[mask_OV]
   print(OVp)
if FileName[0] == 'H':
    Vbd_ref = round(Vbd)
    Vbias_int = Vbias[Vbias % 1 == 0]
    OVp_arr = Vbias_int - Vbd_ref
    OVp = OVp_arr[:Vpts-1]
    print(OVp)

# =============================================================================
# 5) Reference photodiode: photocurrent -> photon flux proxy vs wavelength
# =============================================================================
Iref = [] 
Ipico = [] 
columns = defaultdict(list) 

with open(file2) as f:
    reader = csv.DictReader(f) 
    for row in reader: 
        for (k,v) in row.items(): 
            columns[k].append(v)   

I_all = np.asarray(columns['PhotoCurrent [A]'], float)
Lambda_pd = np.asarray(columns['Wavelength [nm]'], float)  

for ind, l in enumerate(Lambda):
    match = np.where(Lambda_pd == l)[0]
    if len(match) > 0:
        Iref.append(I_all[match[0]])
        Ipico.append(I_all[match[0]])
    else:
        Iref.append(0.0)
        Ipico.append(0.0)
        print(f"Warning: wavelength {l} not found in PD file")
Ipico = np.array(Ipico)

Iresp_data = np.loadtxt(r"/Users/tiph/Documents/EPFL/M2/TPivb/data/external/responsivity-without-att-extended_all_Lambda.txt")
responsivity_dict = {row[0]: row[1] for row in Iresp_data}

ind = -1
for l in Lambda:
    ind = ind + 1
    if l in responsivity_dict:
        Iresp = responsivity_dict[l]
        Iref[ind] = Iref[ind] / Iresp / 1240 * l
    else:
        print(f"Warning: No responsivity data for wavelength {l}nm")
        Iref[ind] = 0  

# =============================================================================
# 6) Load SiPM light scans and compute derived quantities on a (Vbias, Lambda) grid
# =============================================================================
data_S = np.zeros( (len(Vbias), len(Lambda)) )
data_D = np.zeros( (len(Vbias), len(Lambda)) )
data_I = np.zeros( (len(Vbias), len(Lambda)) )
data_PDE = np.zeros( (len(Vbias), len(Lambda)) )
data_G = np.zeros( (len(Vbias), len(Lambda)) )
data_CxT = np.zeros( (len(Vbias), len(Lambda)) )

i_v = -1
for v in Vbias:
    i_v = i_v + 1
    file3 = str(FileName)+ '_'+str(SiPM_ch)+ "_LGHT_"+str(v).replace(".", "_")+"V.csv"
    columns = defaultdict(list) 
    with open(file3) as f:
        reader = csv.DictReader(f) 
        for row in reader: 
            for (k,j) in row.items(): 
                columns[k].append(j) 
    i_l = -1
    for l in Lambda:
        i_l = i_l + 1
        csv_i = i_l + L_offset          

        V = np.asarray(columns['Voltage [V]'], float)
        I = np.asarray(columns['PhotoCurrent [A]'], float)
        S = np.asarray(columns['SingleRate [Hz]'], float)
        D = np.asarray(columns['DoubleRate [Hz]'], float)

        ctx_temp  = 100 * D[csv_i] / S[csv_i]
        pde_temp  = 100 * (S[csv_i] - Sdark[i_v]) / Iref[i_l] * Area * e
        gain_temp = (I[csv_i] - Idark[i_v]) / ((S[csv_i] - Sdark[i_v]) + (D[csv_i] - Ddark[i_v])) / e

        data_S[i_v][i_l]   = S[csv_i] - Sdark[i_v]
        data_D[i_v][i_l]   = D[csv_i] - Ddark[i_v]
        data_I[i_v][i_l]   = I[csv_i] - Idark[i_v]
        data_G[i_v][i_l]   = gain_temp
        data_PDE[i_v][i_l] = pde_temp
        data_CxT[i_v][i_l] = ctx_temp
        

# =============================================================================
# 7) Breakdown voltage from Gain method
# =============================================================================
Gain = []
eGain = []
i_v = -1
for v in Vbias:
    i_v = i_v + 1
    i_l = -1
    temp = []
    for l in Lambda:
        i_l = i_l + 1
        temp.append(data_G[i_v][i_l])
    Gain.append(np.average(temp))
    eGain.append(np.std(temp))


f1 = plt.figure(1,figsize=(10,10))
p, V = np.polyfit(Gain,Vbias,1,cov = True)
Vbd = p[1]
label = '$V_{bd}$ = '+str(round(Vbd,2))+' $\pm$'+str(round(np.sqrt(V[1][1]),2))+" V"
plt.plot(Vbd, 0,'sr', label = label)
plt.errorbar(Vbias,Gain, yerr = eGain, capsize=5, fmt="ko", markersize=8, ecolor = "black")
p, V = np.polyfit(Vbias,Gain,1,cov = True)
p_fn = np.poly1d(p)
label = 'G/V = '+"{:.3e}".format(p[0])+' $\pm$'+"{:.2e}".format(np.sqrt(V[0][0]))
plt.plot([Vmin-1, Vmax+1], p_fn([Vmin-1, Vmax+1]),'--r', label = label)

plt.xlim(Vbd-1, Vbias[-1]+1)
plt_format_LHCb(title,'Gain','Voltage [V]')
plt.ticklabel_format(axis="y", style="sci", scilimits=(0,0)) 


# =============================================================================
# 8) Interpolate PDE/Gain/CxT to fixed overvoltage points (SAVE FILES PER OV)
# =============================================================================
V_final = []
for ind in OVp:
    V_final.append(Vbd+ind)

Data_S = np.zeros( (len(V_final), len(Lambda)) )
Data_D = np.zeros( (len(V_final), len(Lambda)) )
Data_I = np.zeros( (len(V_final), len(Lambda)) )
Data_PDE = np.zeros( (len(V_final), len(Lambda)) )
Data_G = np.zeros( (len(V_final), len(Lambda)) )
Data_CxT = np.zeros( (len(V_final), len(Lambda)) )

i_l = -1
for l in Lambda:
    i_l = i_l + 1
    i_v = -1
    gain_temp = []
    pde_temp = []
    ctx_temp = []
    srate_temp = []
    for v in Vbias:
        i_v = i_v + 1
        gain_temp.append(data_G[i_v][i_l])
        pde_temp.append(data_PDE[i_v][i_l])
        ctx_temp.append(data_CxT[i_v][i_l])
        srate_temp.append(data_S[i_v][i_l])
    p = np.polyfit(Vbias,gain_temp,4)
    p_fn = np.poly1d(p)
    Data_G[:,i_l] = p_fn(V_final)
    p = np.polyfit(Vbias,pde_temp,4)
    p_fn = np.poly1d(p)
    Data_PDE[:,i_l] = p_fn(V_final)
    p = np.polyfit(Vbias,ctx_temp,4)
    p_fn = np.poly1d(p)
    Data_CxT[:,i_l] = p_fn(V_final)
    p = np.polyfit(Vbias,srate_temp,4)
    p_fn = np.poly1d(p)
    Data_S[:,i_l] = p_fn(V_final)

PDE_avg = np.mean(Data_PDE, axis=1)

# Save overall averaged PDE
csv_filename = f"{FileName}_{SiPM_ch}_PDE_interpolated_avg.csv"
csv_path = os.path.join(output_folder, csv_filename)
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Overvoltage_V", "Bias_V", "PDE_avg"])
    for ov, vbias, pde in zip(OVp, V_final, PDE_avg):
        writer.writerow([ov, vbias, pde])
print(f"Interpolated averaged PDE saved to: {csv_path}")

# ─── MODIFIED: SAVE ONE CSV PER OVERVOLTAGE ─────────────────────────────────
for i in range(len(V_final)):
    ov_str = str(OVp[i]).replace('.', '_')
    csv_filename = f"{FileName}_{SiPM_ch}_PDE_OV_{ov_str}V.csv"
    csv_path = os.path.join(output_folder, csv_filename)
    
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
    
        writer.writerow(["Wavelength_nm", "PDE_%"])
        
        for j, lam in enumerate(Lambda):
            writer.writerow([lam, Data_PDE[i][j]])
            
    print(f"Saved independent OV script file: {csv_path}")
# ─────────────────────────────────────────────────────────────────────────────

# =============================================================================
# 8.1) Extract PDE at 450nm
# =============================================================================
target_lambda = 450 
lambda_idx = np.argmin(np.abs(Lambda - target_lambda))
PDE_450 = []
for i in range(len(OVp)):
    val = Data_PDE[i][lambda_idx]
    PDE_450.append(val)

PDE_450 = np.array(PDE_450)

csv_filename = f"{FileName}_{SiPM_ch}_PDE_450nm.csv"
csv_path = os.path.join(output_folder, csv_filename)
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Overvoltage_V", "PDE_450nm", "PDE_error"])
    for ov, pde in zip(OVp, PDE_450):
        writer.writerow([ov, pde])
print(f"PDE data saved to: {csv_path}")


# =============================================================================
# 9) Plots
# =============================================================================
### PDE plot
f2 = plt.figure(2,figsize=(10,10))
Gain = []
eGain = []
i_v = -1
for v in OVp:
    i_v = i_v + 1
    i_l = -1
    gtemp = []
    pdetemp = []
    for l in Lambda:
        i_l = i_l + 1
        gtemp.append(Data_G[i_v][i_l])
        pdetemp.append(Data_PDE[i_v][i_l])
    Gain.append(np.average(pdetemp))
    eGain.append(np.std(pdetemp))
    label = '$\Delta$V = '+"{:.1f}".format(v)+' V'
    plt.plot(Lambda, Data_PDE[i_v,:],'-o', markersize=8, lw = 4, label = label)
    max_PDE = np.max(Data_PDE[i_v,:])
    
    if dofit == True:
        p = np.polyfit(Lambda, Data_PDE[i_v,:],2)
        p_fn = np.poly1d(p)
        plt.plot(Lambda, p_fn(Lambda),'--k', lw = 2)

plt.ylim(0, 75)
plt.xlim(Lambda[0]-10, Lambda[-1]+20)
plt_format_LHCb(title,'Photon Detection Efficiency [%]','Wavelength [nm]')
plt.legend(fontsize=16, loc='upper right', fancybox=True, shadow=True)

### Cross talk plot
f3 = plt.figure(3,figsize=(10,10))
Gain = []
eGain = []
CxT = []
i_v = -1
for v in OVp:
    i_v = i_v + 1
    i_l = -1
    gtemp = []
    pdetemp = []
    for l in Lambda:
        i_l = i_l + 1
        gtemp.append(Data_CxT[i_v][i_l])
    CxT.append(np.average(gtemp))
    print(f'For OV= {v} DiXt = {CxT[i_v]}')
    eGain.append(np.std(gtemp))

plt.errorbar(OVp,CxT, yerr = eGain, capsize=5, fmt="k--o", markersize=8, lw = 3, ecolor = "black")
print("Cross Talk: ", CxT)
plt.ylim(0,10) 
plt.xlim(OVp[0]-0.2, OVp[-1]+0.2)
plt_format_LHCb(title,'Direct Cross-Talk Probability [%]','Over-voltage [V]')

csv_filename = f"{FileName}_{SiPM_ch}_DiXT_vs_OV.csv"
csv_path = os.path.join(output_folder, csv_filename)
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Overvoltage_V", "Direct_Crosstalk_%", "Error_%"])
    for ov, dixt, err in zip(OVp, CxT, eGain):
        writer.writerow([ov, dixt, err])
print(f"Direct XT data saved to: {csv_path}")

### SiPM singlerate and refPD photocurrent overlay
fig, ax1 = plt.subplots(figsize=(10,10))
i_v = -1
for v in OVp:
    i_v = i_v + 1
    label = '$\Delta$V = '+"{:.1f}".format(v)+' V'
    max_Srate = np.max(Data_S[i_v,:])
    ax1.plot(Lambda[:], Data_S[i_v,:],'-o', markersize=8, lw = 4, label = label) 
ax2 = ax1.twinx()
ax2.plot(Lambda[:], Ipico*1e12, '--', linewidth=4, color="black", label = "ref PD") 

ax1.set_xlabel("Wavelength [nm]", fontsize=22)
ax1.set_ylabel("Single photon rate [Hz]", fontsize=22)
ax2.set_ylabel("Photocurrent [pA]", fontsize=22)
ax1.set_title(title)
ax1.tick_params(axis='both', which='major', labelsize=24)
ax2.tick_params(axis='y', which='major', labelsize=24)
ax1.legend(fontsize=16, loc='lower right', fancybox=True, shadow=True)
ax2.legend(fontsize=16, loc='upper left', fancybox=True, shadow=True)
ax1.grid(which='major', color = 'k', linestyle = '-', linewidth = 1.0, alpha=0.5)
ax1.grid(which='minor', color='dimgrey', linestyle='--', linewidth = 0.5, alpha=0.3)
ax1.yaxis.get_offset_text().set_fontsize(18)
ax2.yaxis.get_offset_text().set_fontsize(18)
ax1.set_xmargin(0.03)
ax1.autoscale(axis="x", tight=False)
ax1.set_ymargin(0.08)
ax1.autoscale(axis="y", tight=False)
ax2.set_ymargin(0.08)
ax2.autoscale(axis="y", tight=False)

os.chdir(home)

pp_G.savefig(f0)
plt.close(0)
pp_G.savefig(f1)
plt.close(1)
pp_G.savefig(f2)
plt.close(2)
pp_G.savefig(f3)
plt.close(3)
pp_G.savefig(fig)
pp_G.close()

os.chdir(home)

print("Analysis complete!")
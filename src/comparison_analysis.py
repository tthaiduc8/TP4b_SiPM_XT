import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import re

data_dir = "/Users/tiph/Documents/EPFL/M2/TPivb/output/FBK/"

files_W3_PDE = glob.glob(os.path.join(data_dir, "*W3*_PDE.csv"))

flat_files = [f for f in files_W3_PDE if "_Flat_" in f]
uLens_files = [f for f in files_W3_PDE if "_uLens_" in f]

def get_channel(fname):
    m = re.search(r"ch\d+", fname)
    return m.group(0) if m else None


flat_dict  = {}
for f in flat_files:
    ch = get_channel(f)
    df = pd.read_csv(f)
    flat_dict[ch] = df

uLens_dict  = {}
for f in uLens_files:
    ch = get_channel(f)
    df = pd.read_csv(f)
    uLens_dict[ch] = df

relative_pde = {}
for ch in flat_dict:
    if ch not in uLens_dict:
        print(f'No flat in Ch {ch} -> skipping')
        continue
    
    df_u = uLens_dict[ch]
    df_f = flat_dict[ch]

    pde_flat = df_f["PDE_450"]
    pde_u = df_u["PDE_450"]

    relative_pde[ch] = (pde_u-pde_flat)/pde_flat

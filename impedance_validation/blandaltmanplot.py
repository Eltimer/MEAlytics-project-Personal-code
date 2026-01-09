#%% Imports
import pandas as pd
import h5py
import numpy as np
import matplotlib.pyplot as plt

#%% Setup
# The path to the counted density in ILastik
density_path = "D:/mea_data/cellcountvalidation/counted_cells.csv"

# The paths to the hdf5 files for the different impedances
path_09 = "D:/mea_data/cellcountvalidation/09_impedance.txt"
path_10 = "D:/mea_data/cellcountvalidation/10_impedance.txt"
path_12 = "D:/mea_data/cellcountvalidation/12_impedance.txt"
path_16 = "D:/mea_data/cellcountvalidation/16_impedance.txt"

mapping_path = "D:/mea_data/cellcountvalidation/mapping.txt"
              

#%% Functions

def load_impedance_txt(fileadress):
    outlist = []
    with open(fileadress, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 0:
                value = 0
            else:
                value = float(parts[2].split('-')[0])
            outlist.append(value)
    return outlist
    
def load_mapping_txt(fileadress):
    cols =  ["Index", "WellRow", "WellColumn", "ElectrodeColumn", "ElectrodeRow"]
    mapping = pd.DataFrame(columns = cols)
    with open(fileadress, 'r') as f:
        i = 0
        for line in f:
            parts = line.split()
            temp_df = pd.DataFrame({"Index": [int(float(parts[0]))],
                                    "WellRow": [int(float(parts[1]))],
                                    "WellColumn":[int(float(parts[2]))],
                                    "ElectrodeColumn":[int(float(parts[3]))],
                                    "ElectrodeRow":[int(float(parts[4]))]
                                                })
            mapping = pd.concat([mapping, temp_df])
            i += 1
        mapping.set_index("Index", inplace=True)
        return mapping

def bland_altman_plot(data1, data2, day,labels=['impedance', 'density']):
    """
    Maak een Bland-Altman plot van twee lijsten met metingen
    
    Parameters:
    ----------
    data1, data2 : list of array
        Twee lijsten met dezelfde lengte
    labels : list, optional
        Labels voor de assen
    """
    data1 = np.asarray(data1)
    data2 = np.asarray(data2)
    
    # Bereken verschillen en gemiddelden
    mean = (data1 + data2) / 2
    diff = data1 - data2
    
    # Statistieken
    mean_diff = np.mean(diff)
    std_diff = np.std(diff)
    
    # Bereken limits of agreement
    loa_upper = mean_diff + 1.96 * std_diff
    loa_lower = mean_diff - 1.96 * std_diff
    
    # Maak de plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Scatter plot
    ax.scatter(mean, diff, alpha=0.6, edgecolors='k', s=50)
    
    # Mean difference line
    ax.axhline(y=mean_diff, color='red', linestyle='--', linewidth=2, 
               label=f'Gemiddeld verschil: {mean_diff:.3f}')
    
    # Limits of agreement
    ax.axhline(y=loa_upper, color='gray', linestyle='--', linewidth=1.5)
    ax.axhline(y=loa_lower, color='gray', linestyle='--', linewidth=1.5)
    
    # Fill between limits
    ax.fill_between([mean.min(), mean.max()], loa_lower, loa_upper, 
                    alpha=0.1, color='gray', label="95% Limits of Agreement")
    
    # Labels en titel
    ax.set_xlabel(f'Gemiddelde van {labels[0]} en {labels[1]}', fontsize=12)
    ax.set_ylabel(f'Verschil ({labels[0]} - {labels[1]})', fontsize=12)
    ax.set_title(f'Bland-Altman Plot van dag {day}', fontsize=14, fontweight='bold')
    
    # Grid en legenda
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    # Toon statistieken in tekstbox
    stats_text = f'Mean difference: {mean_diff:.3f}\n'
    stats_text += f'95% LoA: [{loa_lower:.3f}, {loa_upper:.3f}]\n'
    stats_text += f'SD: {std_diff:.3f}'
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    fig.show()
    x = input("press ENTER")
    return fig, ax, {'mean_diff': mean_diff, 'loa_upper': loa_upper, 'loa_lower': loa_lower, 'std_diff': std_diff}

def normalise_impedance(input):
    # Create an empty list for the outputs
    out = []
    maxi = max(input)
    mini = min(input)
    # Loop through each electrode in the impendance data
    for value in input:

        # Normalise the impedance for this electrode
        norm = (value - mini) / (maxi - mini)

        # Save the normalised impedance
        out.append(norm)

    return out

def normalise_density(input):
    # Create an empty list for the outputs
    out = []
    maxi = max(input)
    # Loop through each electrode in the impendance data
    for value in input:

        # Normalise the impedance for this electrode
        norm = value / maxi

        # Save the normalised impedance
        out.append(norm)

    return out

#%% Data retrieval impedance
impedance_09 = load_impedance_txt(path_09)
impedance_10 = load_impedance_txt(path_10)
impedance_12 = load_impedance_txt(path_12)
impedance_16 = load_impedance_txt(path_16)

norm_impedance_09 = normalise_impedance(impedance_09)
norm_impedance_10 = normalise_impedance(impedance_10)
norm_impedance_12 = normalise_impedance(impedance_12)
norm_impedance_16 = normalise_impedance(impedance_16)


# Load mapping
mapping = load_mapping_txt(mapping_path)



#%% Data retrieval density
density_df = pd.read_csv(density_path, header = None)
density_df = density_df[0].str.split(',', expand=True)
density_df.columns = ['electrode', 'value']

# Make list of 0 with length of amount of electrodes (384) for every day measured
density_09 = [0 for i in range(384)]
density_10 = [0 for i in range(384)]
density_12 = [0 for i in range(384)]
density_16 = [0 for i in range(384)]

# Loop trough density dataframe and get day and location on plate from mapping.
# This will make the density list have the same structure as the impedance.
# The impedance lists are already based on mapping, due to Axion's workflow.
for index, row in density_df.iterrows():
    value = float(row["value"])
    electrode_name = row["electrode"] # 16_D6_0_r4k4 is an example of a name (sorry for the crypticness here) (timestress)
    day = int(electrode_name.split("_")[0]) # Day
    wc = int(electrode_name.split("_")[1][1]) # Well col
    wr = int(ord(electrode_name.split("_")[1][0])) - 64 # Well row
    er = int(electrode_name.split("_")[3][1]) # Electrode row
    ec = int(electrode_name.split("_")[3][3]) # Electrode col

    # Get index from mapping
    index = mapping.loc[(mapping['WellRow'] == wr) & 
                        (mapping['WellColumn'] == wc) & 
                        (mapping['ElectrodeColumn'] == ec) & 
                        (mapping['ElectrodeRow'] == er)
                        ].index[0]
    
    if day == 9:
        density_09[index - 1] = value
    elif day == 10:
        density_10[index - 1] = value
    elif day == 12:
        density_12[index - 1] = value
    elif day == 16:
        density_16[index - 1] = value
    else:
        print("ERROR: DAY NOT FOUND")

norm_density_09 = normalise_density(density_09)
norm_density_10 = normalise_density(density_10)
norm_density_12 = normalise_density(density_12)
norm_density_16 = normalise_density(density_16)

# Execute the bland Altman plot for every day

bland_altman_plot(norm_impedance_09, norm_density_09, 9)
bland_altman_plot(norm_impedance_10, norm_density_10, 10)
bland_altman_plot(norm_impedance_12, norm_density_12, 12)
bland_altman_plot(norm_impedance_16, norm_density_16, 16)

    







#%% Code
#print(density_df)


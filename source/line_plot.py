from source.line_models import load_data_line_1D
from tools.axes import setAxesPlotV1
from tools.units import *

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.offsetbox import AnchoredText

plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams['font.size'] = 9

def add_anchored_text(ax, text, loc='upper right', fontsize=7, pad=0.2):
    anchored_text = AnchoredText(text, loc=loc, prop={'fontsize': fontsize})
    # Customize the box appearance
    anchored_text.patch.set_boxstyle(f"square,pad={pad}")  # Rounded box with padding
    anchored_text.patch.set_linewidth(0.5)  # Thinner border
    anchored_text.patch.set_edgecolor("black")  # Border color
    anchored_text.patch.set_alpha(0.8)  # Adjust transparency (0 = fully transparent, 1 = solid)
    ax.add_artist(anchored_text)

def plot_max_strain(model, out_file = None, titlex = None):
    
    pipes_coor  = model['db']['pipes_coor'][:,1] / m
    ground_coor = model['db']['ground_coor'][:,1]

    max_strain  = np.max(np.abs(model['db']['pipes_stressStrain_02']), axis=0)[2::2]
    print('Max Strain:', max(max_strain))

    fig, ax = setAxesPlotV1(
        dim=[5, 2.0],
        xlim=[0, pipes_coor[-1]],
        ylim=[0, 0.035],
        xtick=[100, 20],
        ytick=[0.01, 0.002]
    )

    ax.set_ylabel('Strain, $\\epsilon$', fontsize=10)
    ax.set_xlabel('Pipe Length (m)', fontsize=10)

    id_start = model['id_start']
    pipes = model['pipes'][id_start - 1:]

    for pipe_type in model['pipe_types'].keys():
        indexs = [i for i, x in enumerate(pipes) if x == pipe_type]
        ax.scatter(pipes_coor[indexs], max_strain[indexs], color=model['pipe_types'][pipe_type]['pColor'], facecolors='none', marker='o', s=10, zorder=50, label=model['pipe_types'][pipe_type]['pLabel'], linewidth=0.8)

    add_anchored_text(ax, f'$\\epsilon_{{max.}}$ {max(max_strain):.3f}', loc='upper right', fontsize=7, pad=0.08)
    
    if titlex:
        fig.text(0.5, 0.99, titlex, ha='center', va='center', fontsize=9)

    if out_file is None:
        out_file = f"{model['img']}/max_strain.png"

    plt.savefig(out_file, dpi=300, transparent=False, bbox_inches='tight')
    plt.close(fig)

def get_index_time_max_strain(model, max_strain = 0.022):
    strains = np.abs(model['db']['pipes_stressStrain_02'])[:, 2::2]
    times = model['db']['pipes_stressStrain_02'][:, 0]
    max_strain = 0.0
    i = 0
    while max_strain < 0.022:
        max_strain = np.max(strains[i])
        i += 1
    print('Index:', i, times[i], max_strain)
    plot_strain_time(model, times[i])

def plot_strain_time(model, t):
    pipes_coor  = model['db']['pipes_coor'][:,1] / m
    time = model['db']['pipes_stressStrain_02'][:, 0]

    # get index of time equal or greater than t
    index = np.where(time >= t)[0][0]
    print('Index:', index, t, time[index])

    strain = model['db']['pipes_stressStrain_02'][index, 2::2]
    print('Max Strain:', max(strain))

    fig, ax = setAxesPlotV1(
        dim=[5, 4],
        xlim=[0, pipes_coor[-1]],
        ylim=[-0.035, 0.035],
        xtick=[100, 20],
        ytick=[0.01, 0.002]
    )

    ax.set_ylabel('Strain, $\\epsilon$', fontsize=10)
    ax.set_xlabel('Pipe Length (m)', fontsize=10)

    for pipe_type in model['pipe_types'].keys():
        indexs = [i for i, x in enumerate(model['pipes']) if x == pipe_type]
        ax.scatter(pipes_coor[indexs], strain[indexs], color=model['pipe_types'][pipe_type]['pColor'], facecolors='none', marker='o', s=15, zorder=50, label=model['pipe_types'][pipe_type]['pLabel'])
        ax.plot(pipes_coor[indexs], strain[indexs], color=model['pipe_types'][pipe_type]['pColor'], linewidth=0.4, linestyle='--')
    fig_path = f"{model['img']}/strain_time_{t}.png"
    plt.savefig(fig_path, dpi=300, transparent=False, bbox_inches='tight')
    plt.close(fig)

def plot_strain_by_coor(model, x = 100, pipe_type = 'jSteel'):
    pipes_coor  = model['db']['pipes_coor'][:,1] / m
    time = model['db']['pipes_stressStrain_02'][:, 0]
    strain = model['db']['pipes_stressStrain_02'][:, 2::2]

    indexs = [i for i, x in enumerate(model['pipes']) if x == pipe_type]
    # get index that included in indexs and coor >= x
    index = [i for i in indexs if pipes_coor[i] >= x][0]
    print('Index:', index, x, pipes_coor[index])

    fig, ax = setAxesPlotV1(
        dim=[10, 4],
        xlim=[0, time[-1]],
        ylim=[-0.03, 0.03],
        xtick=[100, 20],
        ytick=[0.01, 0.002]
    )

    ax.set_ylabel('Strain, $\\epsilon$', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=10)

    ax.plot(time, strain[:,index], color=model['pipe_types'][pipe_type]['pColor'], linewidth=0.4, label=model['pipe_types'][pipe_type]['pLabel'])
    fig_path = f"{model['img']}/strain_coor_{x}.png"
    plt.savefig(fig_path, dpi=300, transparent=False, bbox_inches='tight')
    plt.close(fig)

def plot_force_by_time(time, force, out_file):
    force = force / kN
    max_force = np.max(np.abs(force)) * 1.1

    fig, ax = setAxesPlotV1(
        dim=[3, 2],
        xlim=[0, time[-1]],
        ylim=[-max_force, max_force],
        xtick=[100, 20],
        ytick=[50, 10]
    )

    ax.set_ylabel('Force, $F$ (kN)', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=10)

    ax.plot(time, force, color='red', linewidth=1.5)
    plt.savefig(out_file, dpi=300, transparent=False, bbox_inches='tight')
    plt.close(fig)

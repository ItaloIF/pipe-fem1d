from tools.axes import setAxesPlotV1
import matplotlib.pyplot as plt
import numpy as np

def plot_wave_disp(time, disp, max, id, fig_path, color = 'blue'):
    pgd = np.max(np.abs(disp))
    pgd_offset = 1.1 * max
    xlim = [0, time[-1]]
    ylim = [-pgd_offset, pgd_offset]

    fig, ax = setAxesPlotV1(
        dim=[4.5, 1.5],
        xlim=xlim,
        ylim=ylim,
        xtick=[50, 10],
        ytick=[5, 1]
    )

    ax.set_xlabel('Time (s)', fontsize=10)
    ax.set_ylabel('Disp. (cm)', fontsize=10)

    ax.plot(time, disp, color=color, linewidth=1)
    ax.text(0.98, 0.93, f'{id} | PGD = {pgd:.2f} cm', ha='right', va='top', transform=ax.transAxes, fontsize=10, color=color)

    plt.savefig(fig_path, dpi=300, transparent=False, bbox_inches='tight')
    plt.close(fig)

def plot_wave_disp_01(time, disp, delta, fig_path):
    pgd = np.max(np.abs(disp))
    pgd_offset = 1.1 * pgd
    xlim = [0, time[-1]]
    ylim = [-pgd_offset, pgd_offset]
    disp = np.concatenate((np.zeros(int(delta / 0.01)), disp))[:time.size]

    fig, ax = setAxesPlotV1(
        dim=[2, 1],
        xlim=xlim,
        ylim=ylim,
        xtick=[100, 20],
        ytick=[8, 4]
    )
    plt.axis('off')
    ax.plot(time, disp, color='red', linewidth=1.5)
    plt.savefig(fig_path, dpi=100, transparent=False, bbox_inches='tight')
    plt.close(fig)

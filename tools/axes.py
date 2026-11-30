import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import ticker

mpl.rcParams['font.family'] = 'Roboto'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1
plt.rcParams['axes.axisbelow'] = False

def setAxesPlotV1(dim, xlim, ylim, xtick, ytick, aspect = ''):
    fig, ax = plt.subplots(figsize = dim)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.xaxis.set_tick_params(which='major', size=5, width=.6, direction='in', top='on')
    ax.xaxis.set_tick_params(which='minor', size=3.5, width=.4, direction='in', top='on')
    ax.yaxis.set_tick_params(which='major', size=6, width=.6, direction='in', right='on')
    ax.yaxis.set_tick_params(which='minor', size=3.5, width=.4, direction='in', right='on')
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(xtick[0]))
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(xtick[1]))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(ytick[0]))
    ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(ytick[1]))

    if aspect == 'equal_major':
        ax.set_aspect(xtick[0] / ytick[0])

    plt.tight_layout()
    return fig, ax
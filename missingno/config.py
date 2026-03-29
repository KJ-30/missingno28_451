"""Configuration module for missingno visualizations."""
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import gridspec
import warnings


class _ChartConfig:
    """Internal class for managing chart configuration and applying common styling."""

    def __init__(self, figsize=None, fontsize=16, label_rotation=45):
        self.figsize = figsize
        self.fontsize = fontsize
        self.label_rotation = label_rotation
        self._ax = None
        self._gs = None

    def get_figsize(self):
        """Return the figure size."""
        return self.figsize

    def apply_config(self, ax, chart_type):
        """Apply common styling configuration to the axis.

        :param ax: The matplotlib axis to configure.
        :param chart_type: The type of chart ('matrix', 'bar', 'heatmap', 'dendrogram').
        """
        if chart_type == 'matrix':
            ax.set_aspect('auto')
            ax.grid(visible=False)
            ax.xaxis.tick_top()
            ax.xaxis.set_ticks_position('none')
            ax.yaxis.set_ticks_position('none')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
        elif chart_type == 'bar':
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.xaxis.set_ticks_position('none')
            ax.yaxis.set_ticks_position('none')
        elif chart_type == 'heatmap':
            ax.xaxis.tick_bottom()
            ax.xaxis.set_ticks_position('none')
            ax.yaxis.set_ticks_position('none')
            ax.patch.set_visible(False)
        elif chart_type == 'dendrogram':
            ax.set_aspect('auto')
            ax.grid(visible=False)
            ax.xaxis.set_ticks_position('none')
            ax.yaxis.set_ticks_position('none')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.patch.set_visible(False)

    def create_figure(self, sparkline=False, width_ratios=(15, 1)):
        """Create figure and grid specification.

        :param sparkline: Whether to create space for sparkline.
        :param width_ratios: Width ratios for grid spec.
        :return: Tuple of (figure, gridspec, primary_axis, secondary_axis or None).
        """
        fig = plt.figure(figsize=self.figsize)
        if sparkline:
            gs = gridspec.GridSpec(1, 2, width_ratios=width_ratios)
            gs.update(wspace=0.08)
            ax1 = plt.subplot(gs[1])
            ax0 = plt.subplot(gs[0])
            return fig, gs, ax0, ax1
        else:
            gs = gridspec.GridSpec(1, 1)
            ax0 = plt.subplot(gs[0])
            return fig, gs, ax0, None

    def setup_axis(self, ax=None):
        """Setup axis, creating new figure if needed.

        :param ax: Optional existing axis.
        :return: The axis to use.
        """
        if ax is None:
            plt.figure(figsize=self.figsize)
            return plt.gca()
        return ax

    @staticmethod
    def remove_spines(ax):
        """Remove all spines from an axis."""
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

    @staticmethod
    def hide_ticks(ax):
        """Hide axis ticks."""
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')

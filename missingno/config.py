import matplotlib as mpl


class _ChartConfig:
    def __init__(self, figsize=None, fontsize=16, color=None, label_rotation=45,
                 labels=None, cmap=None, vmin=None, vmax=None, log=False,
                 orientation=None, cbar=True, sparkline=True, width_ratios=(15, 1),
                 freq=None, filter=None, n=0, p=0, sort=None):
        self.figsize = figsize
        self.fontsize = fontsize
        self.color = color
        self.label_rotation = label_rotation
        self.labels = labels
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.log = log
        self.orientation = orientation
        self.cbar = cbar
        self.sparkline = sparkline
        self.width_ratios = width_ratios
        self.freq = freq
        self.filter = filter
        self.n = n
        self.p = p
        self.sort = sort

    def get_figsize(self):
        return self.figsize

    def apply_config(self, ax, chart_type):
        if chart_type == 'matrix':
            self._apply_matrix_config(ax)
        elif chart_type == 'bar':
            self._apply_bar_config(ax)
        elif chart_type == 'heatmap':
            self._apply_heatmap_config(ax)
        elif chart_type == 'dendrogram':
            self._apply_dendrogram_config(ax)
        elif chart_type == 'sparkline':
            self._apply_sparkline_config(ax)
        return ax

    def _apply_matrix_config(self, ax):
        ax.set_aspect('auto')
        ax.grid(visible=False)
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

    def _apply_bar_config(self, ax):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')

    def _apply_heatmap_config(self, ax):
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')
        ax.patch.set_visible(False)

    def _apply_dendrogram_config(self, ax):
        ax.set_aspect('auto')
        ax.grid(visible=False)
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.patch.set_visible(False)

    def _apply_sparkline_config(self, ax):
        ax.grid(visible=False)
        ax.set_aspect('auto')
        if int(mpl.__version__[0]) <= 1:
            ax.set_axis_bgcolor((1, 1, 1))
        else:
            ax.set_facecolor((1, 1, 1))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_ymargin(0)

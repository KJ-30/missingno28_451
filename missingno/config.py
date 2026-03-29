import matplotlib as mpl

class _ChartConfig:
    """Internal configuration class for matplotlib chart styling."""
    
    def __init__(self, fontsize=16, label_rotation=45):
        self.fontsize = fontsize
        self.label_rotation = label_rotation
    
    @staticmethod
    def get_figsize(df, orientation=None, default=(25, 10)):
        """
        Calculate appropriate figure size based on DataFrame and orientation.
        
        Args:
            df: Input DataFrame
            orientation: Plot orientation ('bottom', 'top', 'left', 'right') or None
            default: Default figure size for small datasets
            
        Returns:
            Tuple of (width, height) figure dimensions
        """
        if len(df.columns) <= 50 or orientation in ('top', 'bottom'):
            return default
        return (25, (25 + len(df.columns) - 50) * 0.5)
    
    def apply_config(self, ax, chart_type, **kwargs):
        """
        Apply common visualization configuration to matplotlib axes.
        
        Args:
            ax: Matplotlib axis to configure
            chart_type: Type of chart ('matrix', 'bar', 'heatmap', 'dendrogram', 'sparkline')
            **kwargs: Additional configuration parameters specific to chart type
        """
        # Remove extraneous default visual elements
        ax.set_aspect('auto')
        ax.grid(visible=False)
        
        # Hide all spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        # Remove tick positions
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')
        
        if chart_type == 'matrix':
            self._apply_matrix_config(ax, **kwargs)
        elif chart_type == 'sparkline':
            self._apply_sparkline_config(ax, **kwargs)
        elif chart_type == 'bar':
            self._apply_bar_config(ax, **kwargs)
        elif chart_type == 'heatmap':
            self._apply_heatmap_config(ax, **kwargs)
        elif chart_type == 'dendrogram':
            self._apply_dendrogram_config(ax, **kwargs)
    
    def _apply_matrix_config(self, ax, **kwargs):
        """Apply matrix-specific configuration."""
        ax.xaxis.tick_top()
        df = kwargs.get('df')
        labels = kwargs.get('labels')
        width = df.shape[1] if df is not None else 0
        
        if labels or (labels is None and width <= 50):
            ha = 'left'
            ax.set_xticks(list(range(0, width)))
            ax.set_xticklabels(
                list(df.columns) if df is not None else [],
                rotation=self.label_rotation,
                ha=ha,
                fontsize=self.fontsize
            )
        else:
            ax.set_xticks([])
        
        # Set y-ticks (for non-freq case, freq case handled separately)
        if not kwargs.get('has_freq', False):
            if df is not None:
                ax.set_yticks([0, df.shape[0] - 1])
                ax.set_yticklabels(
                    [1, df.shape[0]],
                    fontsize=int(self.fontsize / 16 * 20),
                    rotation=0
                )
    
    def _apply_sparkline_config(self, ax, **kwargs):
        """Apply sparkline-specific configuration."""
        # Set background color
        if int(mpl.__version__[0]) <= 1:
            ax.set_axis_bgcolor((1, 1, 1))
        else:
            ax.set_facecolor((1, 1, 1))
        ax.set_ymargin(0)
        
        # Sparkline has no visible ticks by default
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _apply_bar_config(self, ax, **kwargs):
        """Apply bar chart-specific configuration."""
        # Bar ticks are handled by the plotting method itself
        pass
    
    def _apply_heatmap_config(self, ax, **kwargs):
        """Apply heatmap-specific configuration."""
        ax.xaxis.tick_bottom()
        ax.patch.set_visible(False)
        
        # Update tick labels
        ax.set_xticklabels(
            ax.xaxis.get_majorticklabels(),
            rotation=self.label_rotation,
            ha='right',
            fontsize=self.fontsize
        )
        ax.set_yticklabels(
            ax.yaxis.get_majorticklabels(),
            rotation=0,
            fontsize=self.fontsize
        )
    
    def _apply_dendrogram_config(self, ax, **kwargs):
        """Apply dendrogram-specific configuration."""
        orientation = kwargs.get('orientation', 'bottom')
        ax.patch.set_visible(False)
        
        if orientation == 'bottom':
            ax.xaxis.tick_top()
        
        # Configure label rotation
        if orientation == 'bottom':
            ax.set_xticklabels(
                ax.xaxis.get_majorticklabels(),
                rotation=self.label_rotation,
                ha='left'
            )
        elif orientation == 'top':
            ax.set_xticklabels(
                ax.xaxis.get_majorticklabels(),
                rotation=self.label_rotation,
                ha='right'
            )
        
        # Configure tick sizes
        if orientation in ('bottom', 'top'):
            ax.tick_params(axis='y', labelsize=int(self.fontsize / 16 * 20))
        else:
            ax.tick_params(axis='x', labelsize=int(self.fontsize / 16 * 20))

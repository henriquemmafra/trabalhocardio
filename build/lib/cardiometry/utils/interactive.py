import platform, math
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from math import nan
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, Colormap
from matplotlib.patches import Rectangle
from cardiometry import config, logger, default_offset, OffsetType
from cardiometry.types import UnitMeanStd, UnitFloat, Modality
from cardiometry.utils.colors import anno_colors, t1_cmap, t2_cmap
from typing import TYPE_CHECKING, TypeVar, Generic
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton
if TYPE_CHECKING:
    from cardiometry.image import Image, Mapping, LGE, Fat, Stack
    from cardiometry.evaluation import (
        LGEEvaluation, FatEvaluation,
        MappingStackEvaluation, LGEStackEvaluation, FatStackEvaluation
    )


IT = TypeVar('IT', 'Image', 'Mapping', 'LGE', 'Fat')
class InteractivePlot(Generic[IT]):
    fig: Figure
    
    def __init__(self, stack: 'Stack[IT]') -> None:
        self.stack = stack
        self.p = 0
        self.s = self.stack.n_slices - 1
    
    def init_navigation(self) -> None:
        if mpl.get_backend().lower() != 'qtagg':
            logger.warning('Qt backend is recommended for matplotlib interactive plotting; '
                           f'currently: {mpl.get_backend()}')
        def navigate(event) -> None:
            match event.key:
                case 'right':
                    self.p = (self.p+1) % self.stack.n_phases
                    self._draw()
                case 'left':
                    self.p = (self.p-1) % self.stack.n_phases
                    self._draw()
                case 'up':
                    self.s = (self.s+1) % self.stack.n_slices
                    self._draw()
                case 'down':
                    self.s = (self.s-1) % self.stack.n_slices
                    self._draw()
        self.fig.canvas.mpl_connect('key_press_event', navigate)

    def _draw(self) -> None:
        if (manager := self.fig.canvas.manager):
            manager.set_window_title(
                f'Phase: {self.p} | Slice: {self.s} '
                f'({self.stack[self.p, self.s].SliceLocation:.1f} mm)'
            )
        self.fig.canvas.draw_idle()
    
    @staticmethod
    def add_geom_toggle_to_axis(fig: Figure, ax: Axes) -> None:
        def toggle_geoms(event) -> None:
            if event.key != 'shift': return
            for artist in list(ax.lines) + ax.collections + ax.patches:
                artist.set_visible(not artist.get_visible())
            fig.canvas.draw_idle()
        fig.canvas.mpl_connect('key_press_event', toggle_geoms)
        fig.canvas.mpl_connect('key_release_event', toggle_geoms)

    @staticmethod
    def add_zoom_to_axis(fig: Figure, ax: Axes) -> None:
        def zoom(event) -> None:
            if event.inaxes != ax: return
            if platform.system() == 'Windows': event.step *= 100
            ax.start_pan(event.x, event.y, button = MouseButton.RIGHT) #type: ignore
            ax.drag_pan(MouseButton.RIGHT, event.key, event.x + event.step, event.y + event.step) #type: ignore
            fig.canvas.draw_idle()
        fig.canvas.mpl_connect('scroll_event', zoom)


class Plot(InteractivePlot[IT]):
    
    def __call__(self, fig: Figure | None = None) -> None:
        with plt.style.context('dark_background'):
            self.fig = fig if fig else plt.figure()
            self.ax = self.fig.add_subplot(5, 1, (1,3))
            self.nav = self.fig.add_subplot(5, 1, (4,5))
            self.init_navigation()
            self.init_overview()
        self.add_zoom_to_axis(self.fig, self.ax)
        self.add_geom_toggle_to_axis(self.fig, self.ax)
        self._draw()
        self.fig.tight_layout()
    
    def init_overview(self) -> None:
        for s in range(n_s := self.stack.n_slices):
            for p in range(n_p := self.stack.n_phases):
                fc = 'black' if not bool(self.stack[p, s].anno) else 'lightsteelblue'
                self.nav.add_patch(
                    Rectangle((p, s), 1, 1, fc=fc, ec='gray', lw=.4)
                )
        self.nav.set(xlim=(0, max(n_p, 20)), ylim=(0, max(n_s, 8)), box_aspect=.6,
                     xticks=np.arange(.5, n_p, 1+(n_p//10)), xticklabels=range(0, n_p, 1+(n_p//10)),
                     yticks=np.arange(.5, n_s, 1+(n_s//10)), yticklabels=range(0, n_s, 1+(n_s//10)))
        self.nav_indicator = self.nav.add_patch(
            Rectangle((self.p, self.s), 1, 1, fc='gainsboro', ec='gray', lw=.4)
        )
        def navigate_overview(event) -> None:
            if (event.inaxes == self.nav and
                event.xdata < self.stack.n_phases and
                event.ydata < self.stack.n_slices):
                self.p, self.s = int(event.xdata), int(event.ydata)
                self._draw()
        self.fig.canvas.mpl_connect('button_press_event', navigate_overview)
    
    def _draw(self) -> None:
        for artist in list(self.ax.lines) + self.ax.collections: artist.remove()
        self.nav_indicator.remove()
        self.stack[self.p, self.s].plot(self.ax, set_data=True)
        self.nav_indicator = self.nav.add_patch(
            Rectangle((self.p, self.s), 1, 1, fc='white', ec='gray', lw=1)
        )
        super()._draw()


def polar_plot(
        axis: Axes | None,
        values: list[list[UnitFloat] | list[UnitMeanStd]],
        normalize: tuple[float, float] = (0, 2000),
        cmap: Colormap | str = t1_cmap,
        ccw: bool = False,
        center: UnitFloat | UnitMeanStd | None = None,
        decimals: int = 0
    ) -> Axes:
    if axis is None: axis = plt.gca()
    if isinstance(cmap, str): cmap = mpl.colormaps[cmap]
    ax = axis.get_figure().add_subplot(axis.get_subplotspec(), projection='polar') # type: ignore
    axis.get_figure().delaxes(axis) # type: ignore
    norm = Normalize(*normalize)
    radius = np.linspace(.15, 1, len(values)+1)[:-1]
    width = (.85 / len(values)) #+ sys.float_info.epsilon
    for slice, y in zip(values, radius):
        for i, v in enumerate(slice):
            dtheta = 2*np.pi / len(slice) #+ sys.float_info.epsilon
            x = (dtheta if ccw else -dtheta) * i + np.pi/2 # clockwise (negative)
            ax.bar(x, width, dtheta, y, color=cmap(norm(v)), lw=1, ec='black')
            rotation = math.degrees(x) % 360 if len(values) >= 6 else 90
            if i == 0 and len(slice) > 1:
                ax.plot([x+dtheta/2]*2, [y, y+width], c='red', lw=1, zorder=10)
            if not v.is_nan:
                std = f"{chr(10) if len(values) < 6 else ''}±{v.std:.{decimals}f}" if isinstance(v, UnitMeanStd) else ''
                ax.text(x, y+width/2, f'{v:.{decimals}f}{std}',
                        ha='center', va='center', size=5+width*10,
                        rotation=rotation-90 if rotation <= 180 else rotation-270, rotation_mode='anchor',
                        c='white', bbox=dict(fc='black', alpha=.6, boxstyle='round', pad=0.2))
    if center and not center.is_nan:
        ax.bar(0, .15, 2*np.pi, 0, color=cmap(norm(center)))
        std = f'{chr(10)}±{v.std:.{decimals}f}' if isinstance(v, UnitMeanStd) else ''
        ax.text(0, 0, f'{center:.{decimals}f}{std}', ha='center', va='center', size=5+width*10,
                c='white', bbox=dict(fc='black', alpha=.6, boxstyle='round', pad=0.2))
    ax.axis('off')
    ax.set_ylim(0, 1.1)
    ax.get_figure().colorbar(
        ScalarMappable(cmap=cmap, norm=norm), cax=ax.inset_axes((0, -.05, 1, .05)),
        orientation='horizontal', label=values[0][0].unit
    )
    return ax


class AHAPlot:

    def __init__(self, stack: 'MappingStackEvaluation') -> None:
        self.stack = stack

    def __call__(
            self, offset: OffsetType = default_offset, ax: Axes | None = None
        ) -> Axes:
        data = self.stack.AHA(offset)
        # data = {k: UnitMeanStd(k, 0, 'ms') for k in range(1, 18)}
        cmap = t1_cmap
        norm = (0, 2000)
        if self.stack.image_cls.modality == Modality.T1_POST:
            cmap = t1_cmap
            norm = (0, 700)
        if self.stack.image_cls.modality == Modality.T2:
            cmap = t2_cmap
            norm = (0, 120)
        # TODO: add ECV
        return polar_plot(
            axis=ax,
            values=[[data[k] if k in data else UnitMeanStd(nan, nan, 'ms') for k in range(13,17)],
                    [data[k] if k in data else UnitMeanStd(nan, nan, 'ms') for k in range(7,13)],
                    [data[k] if k in data else UnitMeanStd(nan, nan, 'ms') for k in range(1,7)]],
            normalize=norm,
            cmap=cmap,
            ccw=True,
            center=data[17] if 17 in data else None
        )


HIST = TypeVar('HIST', 'LGEEvaluation', 'FatEvaluation')
class HistPlot(Generic[HIST]):
    ax: Axes

    def __init__(self, evaluation: HIST) -> None:
        self.evaluation = evaluation

    def plot_histogram(self, thr: int, bin_size: int = 20, label: str = 'Enhancement') -> None:
        pixel_weights = self.evaluation.weights[self.evaluation.weights != 0]
        pixel_values = self.evaluation.image_cls.get_image()[self.evaluation.weights != 0]
        if thr != -1:
            Z = pixel_values >= thr
            data = [pixel_values[~Z], pixel_values[Z]]
            weights = [pixel_weights[~Z], pixel_weights[Z]]
            amount = np.sum(weights[1]) / np.sum(pixel_weights) * 100
        else:
            data = [pixel_values.flat, []]
            weights = [pixel_weights.flat, []]
            amount = 0
        minimum, maximum = min(pixel_values, default=0), max(pixel_values, default=0)
        self.ax.hist(data, weights=weights, bins=range(minimum, maximum, bin_size),
                     label=['', f'{label} {amount:.2f} %'], color=['white', anno_colors['lge']])
        self.ax.set_xticks([minimum, maximum] + ([thr] if thr != -1 else []))
        if any(data[1]): self.ax.legend(prop={'size': 10})


class LGEPlot(HistPlot['LGEEvaluation']):

     def __call__(self, method: str = config['LGE']['Method'], ax: Axes | None = None) -> None:
        with plt.style.context('dark_background'):
            self.ax = plt.gca() if ax is None else ax
            result = self.evaluation.enhancement(method)
            self.plot_histogram(result.threshold, label='GdE Image')


class FatPlot(HistPlot['FatEvaluation']):

    def __call__(self, method: str, ax: Axes | None = None) -> None:
        with plt.style.context('dark_background'):
            self.ax = plt.gca() if ax is None else ax
            result = self.evaluation.enhancement(method)
            self.plot_histogram(result[0], 2, label='Fat Image')


class LGEStackPlot(InteractivePlot['LGE']):

    def __init__(self, evaluation: 'LGEStackEvaluation') -> None:
        super().__init__(evaluation.image_cls)
        self.evaluation = evaluation
    
    def __call__(
            self, method: str = config['LGE']['Method'], figure: Figure | None = None
        ) -> None:
        self.method = method
        with plt.style.context('dark_background'):
            self.fig = plt.figure() if figure is None else figure
            self.ax1 = self.fig.add_subplot(1, 5, (1, 2))
            self.ax2 = self.fig.add_subplot(1, 5, (3, 5))
            self.init_navigation()
        self.ax1.set_aspect('equal', adjustable='datalim')
        # call stack calculation to use contours from different slice
        # LGEPlot only calculates on a per-image basis
        self.lge = self.evaluation.enhancement(method)
        self.fig.suptitle(f'GdE Global by {method}: {self.lge}')
        self.add_zoom_to_axis(self.fig, self.ax1)
        self.add_geom_toggle_to_axis(self.fig, self.ax1)
        self._draw()
        self.fig.tight_layout()
    
    def _draw(self) -> None:
        for artist in list(self.ax1.lines) + self.ax1.collections + self.ax1.patches:
            artist.remove()
        self.ax2.clear()
        image = self.stack[self.p, self.s]
        image.plot(self.ax1, set_data=True)
        image.evaluation.plot(self.method, self.ax2)
        if f'_lge_{self.method}' in image.anno:
            image.anno[f'_lge_{self.method}'].plot(self.ax1, color=anno_colors['lge'])
        super()._draw()


class FatStackPlot(InteractivePlot['Fat']):

    def __init__(self, evaluation: 'FatStackEvaluation') -> None:
        super().__init__(evaluation.image_cls)
        self.evaluation = evaluation
    
    def __call__(self, method: str, figure: Figure | None = None) -> None:
        self.method = method
        with plt.style.context('dark_background'):
            self.fig = plt.figure() if figure is None else figure
            self.ax1 = self.fig.add_subplot(1, 2, 1)
            self.ax2 = self.fig.add_subplot(1, 2, 2)
            self.init_navigation()
        self.ax1.set_aspect('equal', adjustable='datalim')
        self.fig.suptitle(' | '.join([
            f'{k.upper()}: {v}' 
            for k, v in self.evaluation.enhancement(method).items()
        ]))
        self.add_zoom_to_axis(self.fig, self.ax1)
        self.add_geom_toggle_to_axis(self.fig, self.ax1)
        self._draw()
        self.fig.tight_layout()
    
    def _draw(self) -> None:
        for artist in list(self.ax1.lines) + self.ax1.collections + self.ax1.patches:
            artist.remove()
        self.ax2.clear()
        image = self.stack[self.p, self.s]
        image.plot(self.ax1, set_data=True)
        image.evaluation.plot(self.method, self.ax2)
        for target in ['mat', 'eat', 'pat']:
            if f'_{target}_{self.method}' in image.anno:
                image.anno[f'_{target}_{self.method}'].plot(self.ax1, color=anno_colors[target])
        super()._draw()
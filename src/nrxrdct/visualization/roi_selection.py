"""
Interactive polygon ROI selection on a 2-D (or RGB) image, for scripts and
Jupyter notebooks.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.widgets import PolygonSelector


def select_roi(
    image: np.ndarray,
    ax: Optional[plt.Axes] = None,
    cmap: str = "gray",
    title: str = "Draw polygon — click to add vertices, press Enter to confirm",
    **imshow_kwargs,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """
    Display *image* and let the user draw a closed polygon interactively.

    Controls:
        - **Left click** — add a vertex.
        - **Right-click / backspace** — remove the last vertex.
        - **Enter** — confirm the polygon and close the figure.
        - **Escape** — cancel (returns an all-False mask).

    Args:
        image (np.ndarray): 2-D (or 3-D RGB/RGBA) array to display.
        ax (plt.Axes, optional): Existing ``Axes`` to draw into. A new figure
            is created when *None* (default).
        cmap (str): Colormap passed to ``imshow``. Ignored for RGB images.
        title (str): Title shown above the axes.
        **imshow_kwargs: Extra keyword arguments forwarded to ``ax.imshow``.

    Returns:
        mask (np.ndarray): Boolean array of shape ``image.shape[:2]``;
            ``True`` inside the selected polygon, ``False`` outside.
        vertices (list): Polygon vertices as (x, y) tuples in image (pixel)
            coordinates. Empty list if the selection was cancelled.
    """
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(16, 9))
    else:
        fig = ax.figure

    ax.imshow(image, cmap=cmap, **imshow_kwargs)
    ax.set_title(title)

    rows, cols = image.shape[:2]

    _vertices: list[tuple[float, float]] = []
    _done = [False]

    def _onselect(verts: list[tuple[float, float]]) -> None:
        _vertices.clear()
        _vertices.extend(verts)
        _done[0] = True
        if own_figure:
            plt.close(fig)

    selector = PolygonSelector(  # noqa: F841
        ax,
        _onselect,
        props=dict(color="red", linewidth=1.5),
        handle_props=dict(markersize=6),
    )

    def _on_key(event) -> None:
        if event.key == "escape":
            _done[0] = True
            if own_figure:
                plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", _on_key)

    try:
        while not _done[0] and plt.fignum_exists(fig.number):
            plt.pause(0.05)
    except Exception:
        pass

    if not _vertices:
        return np.zeros((rows, cols), dtype=bool), []

    y_idx, x_idx = np.mgrid[:rows, :cols]
    points = np.column_stack([x_idx.ravel(), y_idx.ravel()])
    mask = MplPath(_vertices).contains_points(points).reshape(rows, cols)

    return mask, list(_vertices)


class ROISelection:
    """
    Handle returned by :func:`select_roi_nb`.

    The selection is filled in by matplotlib callbacks while the figure is
    live; read :attr:`mask` / :attr:`verts` in a later notebook cell.

    Attributes:
        verts (list): Polygon vertices as (x, y) tuples in image (pixel)
            coordinates. Empty until a polygon has been closed.
        done (bool): ``True`` once a polygon has been closed (or Escape
            pressed).
    """

    def __init__(self, shape: tuple[int, int]):
        self._shape = shape
        self.verts: list[tuple[float, float]] = []
        self.done: bool = False
        self.fig = None
        self.ax = None
        self.selector = None  # keep a reference so it isn't garbage-collected

    @property
    def mask(self) -> np.ndarray:
        """Boolean array of shape ``image.shape[:2]``, ``True`` inside the
        polygon. All-False if no polygon has been selected."""
        rows, cols = self._shape
        if not self.verts:
            return np.zeros((rows, cols), dtype=bool)
        y_idx, x_idx = np.mgrid[:rows, :cols]
        points = np.column_stack([x_idx.ravel(), y_idx.ravel()])
        return MplPath(self.verts).contains_points(points).reshape(rows, cols)

    def __repr__(self) -> str:
        state = f"{len(self.verts)} vertices" if self.verts else "no polygon yet"
        return f"ROISelection({state}, done={self.done})"


def select_roi_nb(
    image: np.ndarray,
    ax: Optional[plt.Axes] = None,
    cmap: str = "gray",
    title: str = "Draw polygon — click to add vertices, click the first vertex to close",
    **imshow_kwargs,
) -> ROISelection:
    """
    Jupyter-native, non-blocking version of :func:`select_roi`.

    Displays the image and returns immediately with an :class:`ROISelection`
    handle. Draw the polygon in the figure, then read the result in the
    **next** cell::

        sel = select_roi_nb(image)      # cell 1: draw the polygon
        mask, verts = sel.mask, sel.verts   # cell 2

    The cell must not block: ipympl needs the kernel to be idle to render the
    figure and to receive mouse/keyboard events.

    Requirements:
        - ``%matplotlib widget`` (ipympl) must be active in the notebook.

    Controls:
        - **Left click** — add a vertex.
        - **Click the first vertex** — close and confirm the polygon.
        - **Escape** — clear the polygon / cancel.
        - After closing, drag vertices to adjust; :attr:`ROISelection.verts`
          stays up to date.

    Args:
        image (np.ndarray): 2-D (or 3-D RGB/RGBA) array to display.
        ax (plt.Axes, optional): Existing ``Axes`` to draw into. A new figure
            is created when *None* (default).
        cmap (str): Colormap passed to ``imshow``. Ignored for RGB images.
        title (str): Title shown above the axes.
        **imshow_kwargs: Extra keyword arguments forwarded to ``ax.imshow``.

    Returns:
        ROISelection: handle exposing ``.mask``, ``.verts`` and ``.done``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(16, 9))
    else:
        fig = ax.figure

    ax.imshow(image, cmap=cmap, **imshow_kwargs)
    ax.set_title(title)

    sel = ROISelection(image.shape[:2])
    sel.fig, sel.ax = fig, ax

    def _onselect(verts: list[tuple[float, float]]) -> None:
        sel.verts = list(verts)
        sel.done = True
        ax.set_title(f"ROI selected ({len(verts)} vertices)")
        fig.canvas.draw_idle()

    def _on_key(event) -> None:
        if event.key == "escape":
            sel.verts = []
            sel.done = True
            ax.set_title("ROI cancelled")
            fig.canvas.draw_idle()

    sel.selector = PolygonSelector(
        ax,
        _onselect,
        useblit=False,
        props=dict(color="red", linewidth=1.5),
        handle_props=dict(markersize=6),
    )
    fig.canvas.mpl_connect("key_press_event", _on_key)

    plt.show()
    return sel
"""BL/NW plots: 2D maps and 1D histograms of baseline and noise width, one page per daughter card.

Used by pathfinder_test.py (the viewer of Step 7.2 / menu 14) and plot_blnw.py (plots from the
history database or a pickle, saved as PNG or PDF). No hardware access.

blnw_results: {"chip_name": [slot, ...], "baseline": {slot: {(row, col): value}}, "NW": {...},
               "pixels": [(row, col), ...] in use, "scan_mode", "started_at",
               "setup": {slot: {"board", "hybrid"}} (optional), "label": title text (optional)}
"""
import re
from contextlib import contextmanager
from pathlib import Path

BLNW_KEYS = "<- / -> daughter card    m maps    h histograms    Tab switch    n pixel numbers on/off    q close"


def blnw_pages(chip_names, mapping=None):
    """Group the BL/NW chips into pages of four columns.

    Pathfinder: one page per daughter card; the columns are the four hybrids in a fixed
    order (index_base .. index_base+3), and a hybrid that was not scanned is None.
    Mappings with at most one hybrid per daughter card (Eliminator): the chips in
    selection order, four per page.
    Returns [(page title, [(column label, chip id or None) x 4]), ...].
    """
    parsed = []
    for name in chip_names:
        match = re.fullmatch(r"D(\d+)H(\d+)", name)
        if match is None:
            raise ValueError(f"Unexpected ETROC id {name!r}; expected DnHm")
        parsed.append((int(match.group(1)), int(match.group(2)), name))
    if mapping:
        base = mapping.get("index_base", 1)
        per_daughter = {}
        for cfg in mapping["etrocs"].values():
            per_daughter[cfg["daughter"]] = per_daughter.get(cfg["daughter"], 0) + 1
        one_per_daughter = max(per_daughter.values()) <= 1
    else:
        base = 0 if any(h == 0 for _, h, _ in parsed) else 1
        one_per_daughter = False
    if one_per_daughter:
        names = [name for _, _, name in parsed]
        pages = []
        for start in range(0, len(names), 4):
            chunk = names[start:start + 4]
            pages.append((f"ETROCs {start + 1}-{start + len(chunk)} of {len(names)}",
                          [(name, name) for name in chunk] + [("", None)] * (4 - len(chunk))))
        return pages
    outside = [name for _, h, name in parsed if not base <= h <= base + 3]
    if outside:
        raise ValueError(f"Hybrid number outside {base}..{base + 3}: {outside}")
    pages = []
    for daughter in sorted({d for d, _, _ in parsed}):
        present = {h: name for d, h, name in parsed if d == daughter}
        pages.append((f"D{daughter}", [(f"D{daughter}H{h}", present.get(h)) for h in range(base, base + 4)]))
    return pages


@contextmanager
def _cms_style():
    """mplhep CMS style for the BL/NW figures only; yields the mplhep module, or None (default style) if missing."""
    import matplotlib.pyplot as plt
    try:
        import mplhep as hep
    except ImportError:
        print("[WARNING] mplhep is not installed; BL/NW plots use the default matplotlib style.")
        yield None
        return
    # CMS ticks (12 / 6 pt) are long for 2 x 4 small panels: shorter ticks, same 2:1 ratio
    short_ticks = {f"{axis}tick.{kind}.size": size for axis in "xy" for kind, size in (("major", 5), ("minor", 2.5))}
    with plt.style.context([hep.style.CMS, short_ticks]):
        yield hep


def _renderer(fig, blnw_results, mapping, hep):
    """Drawing of one page into fig: draw(page, view, numbers, footer) with view "maps" or "hists".

    Each page is 2 x 4 panels: baseline on the top row, noise width on the bottom row, the
    hybrids H0..H3 as columns. Every baseline map has its own colour scale; noise width uses 0..15.
    Only the pixels in blnw_results["pixels"] (the pixels in use) are shown.
    Returns an object with .pages, .has_hists, .draw and .resize (pixel numbers follow the figure width).
    """
    import types
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter, NullLocator
    from datetime import datetime

    pages = blnw_pages(blnw_results["chip_name"], mapping)
    names = blnw_results.get("setup") or {}     # slot -> {"board", "hybrid", ...} from --setup; empty without it

    def page_title(title, columns):
        """Page title, with the board name when every slot on the page has the same one (Pathfinder: one card per page)."""
        boards = {names.get(slot, {}).get("board") for slot, _ in columns if slot}
        board = boards.pop() if len(boards) == 1 else None
        return f"{title} ({board})" if board else title

    def slot_label(slot, columns):
        """The hybrid name from --setup (HYB-112), else the slot (D0H1). The board is added when the
        page mixes boards (Eliminator: one hybrid per card)."""
        info = names.get(slot, {})
        mixed = len({names.get(s, {}).get("board") for s, _ in columns if s}) > 1
        board = info.get("board") if mixed else None
        return " ".join(part for part in (board, info.get("hybrid") or slot) if part)

    in_use = set(map(tuple, blnw_results.get("pixels") or []))
    has_hists = blnw_results.get("scan_mode") in ("all", "etroc")
    rows = (("baseline", "Baseline"), ("NW", "Noise width"))

    scan_text = blnw_results.get("label")
    if not scan_text:
        timestamp = blnw_results.get("started_at")
        if not timestamp:
            scan_text = "scan time unavailable"
        else:
            try:
                scan_text = "scan " + datetime.fromisoformat(str(timestamp)).isoformat(sep=" ", timespec="seconds")
            except (TypeError, ValueError):
                scan_text = "scan " + str(timestamp)

    def build_matrix(key, identity):
        matrix = np.full((16, 16), np.nan)
        for (row, col), value in blnw_results[key].get(identity, {}).items():
            if value is not None and (not in_use or (row, col) in in_use):
                matrix[row, col] = float(value)
        return matrix

    numbers = []      # pixel-number text artists; their size follows the figure width

    def number_size():
        # a map is about 0.7 of a quarter of the figure width; 16 cells per map
        cell_points = fig.get_size_inches()[0] / 4 * 0.7 * 72 / 16
        return max(3.0, min(9.0, 0.42 * cell_points))

    def panel_label(ax, label):
        # CMS label on the left (mplhep), chip and quantity on the right
        if hep is not None:
            hep.cms.text("ETL ETROC", loc=0, ax=ax, fontsize=10)
        else:
            ax.set_title("CMS ETL ETROC", loc="left", fontsize=10, fontweight="bold")
        ax.set_title(label, loc="right", fontsize=10)

    def draw_map(ax, matrix, key, label, show_numbers):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("white")
        limits = dict(vmin=0, vmax=15) if key == "NW" else {}      # baseline: own scale per chip
        view = ax.imshow(np.ma.masked_invalid(matrix), origin="lower", cmap=cmap, interpolation="nearest", **limits)
        panel_label(ax, label)
        ax.invert_xaxis()    # pixel (0,0) is the bottom-right corner, (15,15) the top-left
        ax.set_xticks(range(16))
        ax.set_yticks(range(16))
        ax.tick_params(labelsize=6)
        ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 16, 1), minor=True)
        ax.grid(which="minor", color="lightgray", linewidth=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("Column", fontsize=8)
        ax.set_ylabel("Row", fontsize=8)
        if not np.isfinite(matrix).any():
            ax.text(0.5, 0.5, "no valid results", transform=ax.transAxes, ha="center", va="center")
            return
        # colour bar attached to the map itself, so it always has the map's height
        # (fig.colorbar(ax=ax) sizes it from the grid cell, which is not square)
        colorbar = fig.colorbar(view, cax=ax.inset_axes([1.03, 0.0, 0.05, 1.0]))
        colorbar.ax.tick_params(labelsize=7)
        if key == "NW":
            colorbar.locator = MaxNLocator(integer=True)
            colorbar.formatter = FormatStrFormatter("%.0f")
            colorbar.update_ticks()
        if show_numbers:
            size = number_size()
            for row, col in np.argwhere(np.isfinite(matrix)):
                value = matrix[row, col]
                rgba = view.cmap(view.norm(value))
                brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                numbers.append(ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=size,
                                       color="black" if brightness > 0.5 else "white"))

    def draw_hist(ax, matrix, key, label, show_numbers):
        values = matrix[np.isfinite(matrix)]
        panel_label(ax, label)
        ax.set_xlabel(("Baseline" if key == "baseline" else "Noise width"), fontsize=8)
        ax.set_ylabel("Pixel count", fontsize=8)
        ax.tick_params(labelsize=7)
        if key == "baseline":
            bins = np.linspace(0, 1024, 129)        # 128 bins of 8 DAC codes
            ax.set_xlim(0, 1024)
            ax.set_xticks(range(0, 1001, 100))
        else:
            bins = np.arange(-0.5, 16, 1)           # NW is 0..15: 16 bins of 1, centred on the integers
            ax.set_xlim(-1, 16)                     # margin: the 0 and 15 bins must not sit on the frame
            ax.set_xticks(range(16))
            ax.xaxis.set_minor_locator(NullLocator())   # NW is an integer: no ticks between the bins
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if values.size:
            ax.hist(values, bins=bins, histtype="step", color="#1f77b4", linewidth=1.3)
            # statistics on the side away from the peak, so they do not cover it
            right_half = values.mean() > sum(ax.get_xlim()) / 2
            ax.text(0.03 if right_half else 0.97, 0.95, f"N={values.size}\nMean {values.mean():.2f}\nStd {values.std():.2f}",
                    transform=ax.transAxes, ha="left" if right_half else "right", va="top", fontsize=12)
        else:
            ax.text(0.5, 0.5, "no valid results", transform=ax.transAxes, ha="center", va="center")

    def draw(page, view, show_numbers=True, footer=""):
        fig.clf()
        numbers.clear()
        title, columns = pages[page]
        maps = view == "maps"
        axes = fig.subplots(2, 4, squeeze=False)
        for c, (column, identity) in enumerate(columns):
            for r, (key, name) in enumerate(rows):
                ax = axes[r][c]
                if identity is None:
                    ax.set_axis_off()
                    if column:
                        ax.text(0.5, 0.5, f"{slot_label(column, columns)}\nnot selected", transform=ax.transAxes,
                                ha="center", va="center", color="gray", fontsize=12)
                    continue
                (draw_map if maps else draw_hist)(ax, build_matrix(key, identity), key,
                                                  f"{slot_label(identity, columns)}  {name}", show_numbers)
        fig.suptitle(f"BL/NW  -  {page_title(title, columns)}  -  {'2D maps' if maps else 'Histograms'}  "
                     f"(page {page + 1}/{len(pages)}, {scan_text})", fontsize=13)
        if footer:
            fig.supxlabel(footer, fontsize=9, color="dimgray")

    def resize():
        size = number_size()
        for text in numbers:
            text.set_fontsize(size)

    return types.SimpleNamespace(pages=pages, has_hists=has_hists, draw=draw, resize=resize)


def show_blnw_plots(blnw_results, mapping=None):
    """BL/NW viewer: a single window, one page per daughter card, in the mplhep CMS style.

    Two views: 2D maps and 1D histograms (histograms only for --blnw all / etroc; 4 sample pixels
    are too few). Keys: left/right page, m maps, h histograms, Tab switch, n pixel numbers on/off,
    q close. Blocks until the window is closed. Nothing is saved.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    if not blnw_results.get("chip_name"):
        print("[INFO] No BL/NW results to plot.")
        return
    with _cms_style() as hep:     # key presses redraw inside plt.show(), so still in this style
        fig = plt.figure(figsize=(22, 11), constrained_layout=True)
        render = _renderer(fig, blnw_results, mapping, hep)
        pages = render.pages
        state = {"page": 0, "view": "maps", "numbers": True, "note": ""}

        def draw():
            render.draw(state["page"], state["view"], state["numbers"],
                        BLNW_KEYS + (f"        [{state['note']}]" if state["note"] else ""))
            fig.canvas.draw_idle()

        def on_key(event):
            state["note"] = ""
            if event.key in ("right", "left"):
                state["page"] = (state["page"] + (1 if event.key == "right" else -1)) % len(pages)
            elif event.key == "m":
                state["view"] = "maps"
            elif event.key in ("h", "tab"):
                if render.has_hists:
                    state["view"] = "hists" if event.key == "h" or state["view"] == "maps" else "maps"
                else:
                    state["note"] = "histograms need --blnw all or etroc"
            elif event.key == "n":
                state["numbers"] = not state["numbers"]
                if state["view"] != "maps":
                    state["note"] = f"pixel numbers {'on' if state['numbers'] else 'off'} (shown on the maps)"
            elif event.key in ("q", "escape"):
                plt.close(fig)
                return
            else:
                return
            draw()

        # Matplotlib's own keys (left/right = back/forward, h = home, ...) would clash with the viewer keys.
        manager = fig.canvas.manager
        if manager is not None and getattr(manager, "key_press_handler_id", None) is not None:
            fig.canvas.mpl_disconnect(manager.key_press_handler_id)
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig.canvas.mpl_connect("resize_event", lambda event: render.resize())
        draw()

        backend = matplotlib.get_backend().lower()
        if backend in ("agg", "pdf", "ps", "svg", "cairo", "template") or "inline" in backend:
            print(f"[WARNING] Matplotlib backend '{backend}' cannot open a window (no display?); BL/NW plots not shown.")
            plt.close(fig)
            return
        print(f"[INFO] BL/NW viewer: {len(pages)} page(s). Keys: {BLNW_KEYS}. The script continues after the window is closed.", flush=True)
        plt.show()
        plt.close(fig)


def save_blnw_plots(blnw_results, mapping=None, *, out_dir, stem, fmt="png", numbers=True, dpi=150, footer=""):
    """Save the pages of the viewer: maps, then histograms (all / etroc scans only).

    png: one file per page and view, <stem>_<page>_maps.png / _hists.png (page = D0, D1, ... or p1, p2, ...).
    pdf: one file <stem>.pdf with all pages. Returns the paths written.
    """
    import matplotlib.pyplot as plt

    if fmt not in ("png", "pdf"):
        raise ValueError(f"unknown format {fmt!r}; use png or pdf")
    if not blnw_results.get("chip_name"):
        raise ValueError("no BL/NW results to plot")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with _cms_style() as hep:
        fig = plt.figure(figsize=(22, 11), constrained_layout=True)
        try:
            render = _renderer(fig, blnw_results, mapping, hep)
            views = ["maps"] + (["hists"] if render.has_hists else [])
            pages = [(view, n) for view in views for n in range(len(render.pages))]
            if fmt == "pdf":
                from matplotlib.backends.backend_pdf import PdfPages
                path = out_dir / f"{stem}.pdf"
                with PdfPages(path) as pdf:
                    for view, n in pages:
                        render.draw(n, view, numbers, footer)
                        pdf.savefig(fig)
                written.append(path)
            else:
                for view, n in pages:
                    title = render.pages[n][0]
                    tag = title if re.fullmatch(r"D\d+", title) else f"p{n + 1}"
                    render.draw(n, view, numbers, footer)
                    path = out_dir / f"{stem}_{tag}_{view}.png"
                    fig.savefig(path, dpi=dpi)
                    written.append(path)
        finally:
            plt.close(fig)
    return written

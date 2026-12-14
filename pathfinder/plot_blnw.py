#!/usr/bin/env python3
"""BL/NW plots outside the DAQ: from the BL/NW history database or a pickle backup, saved as PNG or PDF.

No hardware access. The pages are the same as in the viewer of pathfinder_test.py: one page per
daughter card, baseline on top and noise width below, 2D maps and (for all / etroc scans) histograms.
Board and hybrid names come from the database (stored with every scan).

    python3 pathfinder/plot_blnw.py --list                 # the newest scans in the database
    python3 pathfinder/plot_blnw.py                        # the newest scan
    python3 pathfinder/plot_blnw.py 42                     # scan 42 (or its tag 20261213T101500Z)
    python3 pathfinder/plot_blnw.py 42 --chips D0H1,D0H2   # only these slots
    python3 pathfinder/plot_blnw.py blnw_20261213_101500_123456.pkl
    python3 pathfinder/plot_blnw.py 42 --format pdf        # one PDF with all pages
    python3 pathfinder/plot_blnw.py 42 --show              # the paging viewer instead of files

Files go to results/blnw/plots/ (next to the database) or -o DIR:
    png: blnw_scan_0042_<tag>_D0_maps.png, ..._D0_hists.png, ... (one per page and view)
    pdf: blnw_scan_0042_<tag>.pdf
Scans that were interrupted or failed are plotted too (what was measured); the status is in the title.
"""
import argparse
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "results" / "blnw" / "baseline_history.sqlite"


def load_mapping_quiet(path):
    """The mapping used to lay out the pages (Pathfinder or Eliminator); None if it cannot be read."""
    if not path:
        return None
    try:
        from pathfinder_control import load_mapping
        return load_mapping(path)
    except Exception as exc:
        print(f"[WARNING] Cannot read the mapping {path} ({type(exc).__name__}: {exc}); pages are grouped by daughter card")
        return None


def from_database(db_path, ref):
    """blnw_results, stem, footer and mapping path of one scan ('latest', a number or a tag)."""
    from blnw_db import BlnwHistory
    if not db_path.exists():
        sys.exit(f"No BL/NW database at {db_path}")
    with BlnwHistory(db_path, read_only=True) as history:
        if ref == "latest":
            newest = history.list_scans(limit=1)
            if not newest:
                sys.exit(f"No scans in {db_path}")
            ref = newest[0]["scan_id"]
        try:
            scan = history.scan(ref)
        except ValueError as exc:
            sys.exit(str(exc))
        if scan is None:
            sys.exit(f"Scan {ref} is not in {db_path} (see --list)")
        chips = history.conn.execute("SELECT slot, board, hybrid FROM scan_chips WHERE scan_id = ? ORDER BY rowid",
                                     (scan["scan_id"],)).fetchall()
        baseline, nw, pixels = {}, {}, set()
        for chip in chips:
            values = history.pixel_values(scan["scan_id"], chip["slot"])
            baseline[chip["slot"]] = {p: b for p, (b, _) in values.items()}
            nw[chip["slot"]] = {p: n for p, (_, n) in values.items()}
            pixels.update(values)
    status = scan["status"]
    label = f"scan {scan['scan_id']} ({scan['tag']})" + ("" if status == "completed" else f", {status.upper()}")
    results = {
        "chip_name": [chip["slot"] for chip in chips],
        "baseline": baseline,
        "NW": nw,
        "pixels": sorted(pixels),
        "scan_mode": scan["scan_mode"],
        "setup": {chip["slot"]: {"board": chip["board"], "hybrid": chip["hybrid"]} for chip in chips},
        "label": label,
    }
    footer = f"{db_path.name}: scan {scan['scan_id']}, {scan['tag']}, {status}, mode {scan['scan_mode']}, " \
             f"started {scan['started_utc']} UTC" + (f", note: {scan['note']}" if scan["note"] else "")
    return results, f"blnw_scan_{scan['scan_id']:04d}_{scan['tag']}", footer, scan["mapping_file"]


def from_pickle(path):
    """blnw_results, stem, footer and mapping path of a pickle written by pathfinder_test.py."""
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict) or "baseline" not in data or "chip_name" not in data:
        sys.exit(f"{path} is not a BL/NW result file")
    results = dict(data)
    status = "completed" if data.get("completed") else "NOT COMPLETED"
    results["label"] = f"{path.name}" + ("" if data.get("completed") else f", {status}")
    footer = f"{path.name}: mode {data.get('scan_mode')}, started {data.get('started_at')}, {status.lower()}"
    return results, path.stem, footer, data.get("mapping_path")


def print_scans(db_path, limit):
    from blnw_db import BlnwHistory
    if not db_path.exists():
        sys.exit(f"No BL/NW database at {db_path}")
    with BlnwHistory(db_path, read_only=True) as history:
        scans = history.list_scans(limit=limit)
        notes = {row["scan_id"]: row["note"] for row in history.conn.execute("SELECT scan_id, note FROM scans")}
    print(f"{db_path}  (newest {limit})")
    print(f"{'scan':>5}  {'tag':<17} {'status':<12} {'mode':<7} {'note':<24} chips")
    for row in scans:
        note = notes.get(row["scan_id"]) or ""
        note = note if len(note) <= 24 else note[:21] + "..."
        print(f"{row['scan_id']:>5}  {row['tag']:<17} {row['status']:<12} {row['scan_mode'] or '':<7} {note:<24} {row['chips'] or ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", default="latest",
                        help="latest (default), a scan number, a time tag like 20261213T101500Z, or a .pkl file")
    parser.add_argument("--db", default=str(DEFAULT_DB), help=f"BL/NW history database (default: {DEFAULT_DB})")
    parser.add_argument("--list", nargs="?", type=int, const=20, metavar="N", help="List the newest N scans (default 20) and exit")
    parser.add_argument("--chips", help="Only these slots, e.g. D0H1,D0H2")
    parser.add_argument("-o", "--output", help="Output folder (default: plots/ next to the database)")
    parser.add_argument("--format", choices=("png", "pdf"), default="png", help="png: one file per page and view (default); pdf: one file")
    parser.add_argument("--no-numbers", action="store_true", help="No pixel numbers on the maps")
    parser.add_argument("--dpi", type=int, default=150, help="PNG resolution (default 150)")
    parser.add_argument("--mapping", help="Mapping YAML for the page layout (default: the one stored with the scan)")
    parser.add_argument("--show", action="store_true", help="Open the paging viewer instead of saving files")
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    db_path = Path(args.db).expanduser().resolve()
    if args.list is not None:
        print_scans(db_path, args.list)
        return
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")       # files only: works without a display (SSH)

    if args.source.lower().endswith(".pkl"):
        pkl = Path(args.source).expanduser().resolve()
        if not pkl.exists():
            sys.exit(f"No such file: {pkl}")
        results, stem, footer, mapping_path = from_pickle(pkl)
    else:
        results, stem, footer, mapping_path = from_database(db_path, args.source)

    if args.chips:
        wanted = [c.strip() for c in args.chips.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in results["chip_name"]]
        if unknown:
            sys.exit(f"{unknown} not in this scan; it has {results['chip_name']}")
        results["chip_name"] = [c for c in results["chip_name"] if c in wanted]
        stem += "_" + "-".join(results["chip_name"])
    if not results["chip_name"]:
        sys.exit("No chips to plot")

    mapping = load_mapping_quiet(args.mapping or mapping_path)
    from blnw_plot import show_blnw_plots, save_blnw_plots
    print(f"{footer}\nChips: {', '.join(results['chip_name'])}")
    if args.show:
        show_blnw_plots(results, mapping)
        return
    out_dir = Path(args.output).expanduser() if args.output else db_path.parent / "plots"
    written = save_blnw_plots(results, mapping, out_dir=out_dir, stem=stem, fmt=args.format,
                              numbers=not args.no_numbers, dpi=args.dpi, footer=footer)
    print(f"Saved {len(written)} file(s) in {out_dir.resolve()}:")
    for path in written:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()

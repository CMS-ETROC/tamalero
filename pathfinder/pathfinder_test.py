#!/usr/bin/env python3
"""CLI example derived from pathfinder_test.ipynb, sections 0-12.
Notebook-aligned staged diagnostics. WS sections are not included.
Default run is an offline preview. Hardware execution has not been validated.
Place this file in the repository's pathfinder directory.
"""
import argparse
import atexit
import json
import re
import os
import sys
from pathlib import Path


def parse_shorthand(text):
    """'0:1,2,3;2:all' / '2:all,3:all' / '0' / 'all' -> selection dict; ';', '/' or a comma before 'N:' separates boards."""
    text = text.strip()
    if text.lower() == "all":
        return {module: "all" for module in range(7)}
    obj = {}
    for part in text.replace("/", ";").split(";"):
        current = None          # hybrid list of the board being read; None = a bare number starts a new board
        for token in (t.strip() for t in part.split(",")):
            if not token:
                continue
            if ":" in token:    # "2:all" or "0:1": a new board
                module, _, hybrids = token.partition(":")
                hybrids = hybrids.strip().lower()
                if hybrids in ("", "all"):
                    obj[int(module)] = "all"
                    current = None
                else:
                    current = obj[int(module)] = [int(hybrids)]
            elif current is not None:   # "0:1,2,3": 2 and 3 are more hybrids of board 0
                current.append(int(token))
            else:                       # "0" or "0,2": whole boards
                obj[int(token)] = "all"
    if not obj:
        raise ValueError("empty selection")
    return obj


def drop_from_run(args, mapping, rb, ids, chips, trigger_ids, bad_ids):
    """Remove ETROCs from this run: chips, ids, trigger sources, CLI selections and receiver masks.
    Returns (ids, trigger_ids). Only affects the current run."""
    from pathfinder_control import expand_selection, configure_readout_links
    bad_ids = list(bad_ids)
    for identity in bad_ids:
        dropped = chips.pop(identity, None)
        if dropped is not None:
            DROPPED_CHIPS[identity] = dropped
    ids = [i for i in ids if i not in bad_ids]
    if not ids:
        raise RuntimeError("All selected ETROCs were dropped")
    trigger_ids = [i for i in trigger_ids if i not in bad_ids]
    if not trigger_ids:
        raise RuntimeError("All trigger ETROCs were dropped")

    def selection_from_ids(id_list):
        sel = {}
        for item in id_list:
            d, h = map(int, re.fullmatch(r"D(\d+)H(\d+)", item).groups())
            sel.setdefault(d, []).append(h)
        return sel

    args.selection = selection_from_ids(ids)
    if args.trigger_selection is not None:
        args.trigger_selection = selection_from_ids(trigger_ids)
    if args.scan_selection:
        kept = [i for i in expand_selection(mapping, args.scan_selection) if i in ids]
        args.scan_selection = selection_from_ids(kept) if kept else None
    configure_readout_links(rb, mapping, ids)
    return ids, trigger_ids


def selection(value):
    try:
        if not value.lstrip().startswith("{"):
            return parse_shorthand(value)
        obj = json.loads(value)
        if not isinstance(obj, dict) or not obj:
            raise ValueError("selection must be a nonempty JSON object")
        return {int(key): val for key, val in obj.items()}
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mapping", default="pathfinder_mapping.yaml",
                        help="Absolute path or filename relative to repo/pathfinder")
    parser.add_argument("--stage",
                        choices=["preview", "motherboard", "etroc-init", "etroc-power", "links", "eprx-phase-scan", "blnw", "qinj", "cosmics"], default="preview",
                        help="Run all prerequisite sections through this stage and stop there. "
                             "preview: run plan only, no hardware; motherboard: KCU/lpGBT setup; etroc-init: through ETROC initialization (Step 5); "
                             "etroc-power: plus register checks and high power mode (5.1-5.2); links: plus rate/merge and E-link lock check (5.3-6); "
                             "eprx-phase-scan: links plus an EPRX phase-select scan; blnw: through the BL/NW scan (Step 7); "
                             "qinj: thresholds, self-trigger and a charge-injection acquisition; "
                             "cosmics: like qinj but without injection, continuous self-triggered acquisition (see --duration, --chunk-seconds)")
    parser.add_argument("--selection", type=selection, default={0: "all"},
                        help='Daughter cards and hybrids to use. Shorthand: "0:1,2,3;2:all" (D0 H1-H3 and all of D2), "2:all,3:all" (all of D2 and D3), "0" (all of D0), "all" (D0-D6); '
                             'JSON also works, e.g. {"1":"all","3":[1]}. Default: D0, all hybrids')
    parser.add_argument("--trigger-selection", type=selection, default=None,
                        help="Defaults to the readout selection")
    parser.add_argument("--trigger-logic", choices=["or", "and"], default="or")
    parser.add_argument("--ip", default="192.168.0.10")
    parser.add_argument("--rb-id", type=int, default=0)
    parser.add_argument("--board-config", default="default")
    parser.add_argument("--monitor-seconds", type=int, default=3)
    parser.add_argument("--duration", type=int, default=43200, metavar="SECONDS", help="cosmics stage: acquisition time in seconds (default: 43200 = 12 h)")
    parser.add_argument("--note", default="", help="Run note (free text). Stored with a new BL/NW scan (after the note of --setup) and in the cosmics run_info.json. "
                                                    "HV and temperature belong in the --setup file")
    parser.add_argument("--read-interval", type=float, default=0.1, metavar="SECONDS", help="cosmics stage: pause after each FIFO read (default: 0.1); too short can cause uhal UDP errors, too long can overflow the FIFO")
    parser.add_argument("--chunk-seconds", type=int, default=300, metavar="SECONDS", help="cosmics stage: start a new data file every N seconds (default: 300)")
    parser.add_argument("--inject-count", type=int, default=0, metavar="N", help="cosmics stage: also send N single charge-injection pulses within --duration, charge --charge-fc (default: 0 = none; times are saved in injections.csv)")
    parser.add_argument("--inject-mode", choices=["random", "pattern"], default="random", help="cosmics stage with --inject-count: 'random' = random times on the 4 corner pixels of every ETROC (default); 'pattern' = evenly spaced pulses, each with a different pixel pattern (CMS, ETL, ETROC, FNAL, SMU, cross, X, diamond, ring, smiley)")
    parser.add_argument("--blnw", "--pixels", dest="pixels", choices=["sample", "all", "etroc"], default="sample", help="BL/NW coverage: sample=4 pixels/chip; all=256 pixels/chip; etroc=the 64 pixels that spell ETROC, all other pixels stay off (default: sample)")
    parser.add_argument("--no-save", action="store_true", help="Do not save BL/NW pickle results")
    parser.add_argument("--blnw-load", metavar="latest|N|TAG|PKL", default=None,
                        help="Load saved BL/NW instead of scanning: latest = newest completed result per chip in the BL/NW database; "
                             "N or TAG (e.g. 42 or 20261213T153000Z) = that scan; a .pkl path = a pickle file (transition). "
                             "Chips without data are handled by --blnw-missing")
    parser.add_argument("--blnw-db", type=Path, default=None, metavar="SQLITE",
                        help="BL/NW history database (default: pathfinder/results/blnw/baseline_history.sqlite). New scans are written to it; --blnw-load reads it")
    parser.add_argument("--setup", type=Path, default=None, metavar="YAML",
                        help="Setup file: board name per daughter card, hybrid name and HV per hybrid, temperature and note. Stored with every BL/NW scan")
    parser.add_argument("--blnw-match", choices=["name", "slot"], default=None,
                        help="--blnw-load: find a chip's saved BL/NW by its hybrid name from --setup (default with --setup) or by slot such as D0H1 (default without --setup)")
    parser.add_argument("--blnw-missing", choices=["scan", "stop", "slot"], default="scan",
                        help="--blnw-load, chips with no saved result: scan = scan only those chips (default); stop = stop at Step 7.1; "
                             "slot = use the newest result of the same slot (may be another chip)")
    plot_options = parser.add_mutually_exclusive_group()
    plot_options.add_argument("--plot", "--plots", dest="no_plots", action="store_false", help="Include BL/NW plotting in the workflow")
    plot_options.add_argument("--no-plots", "--no-plot", dest="no_plots", action="store_true", help="Skip workflow plots (default); interactive menu 14 remains available")
    parser.set_defaults(no_plots=True)
    parser.add_argument("--trigger-delay", type=int, default=469)
    parser.add_argument("--qinj", "--charge-fc", dest="charge_fc", type=int, default=15, help="qinj stage: injected charge in fC (1..32; default: 15); can be changed later with menu 21")
    parser.add_argument("--qinj-cnt", "--qinj-count", dest="qinj_count", type=int, default=1, help="qinj stage: injection pulse count (default: 1)")
    parser.add_argument("--offset", type=int, default=50, help="Threshold DAC offset above measured baseline (default: 50)")
    parser.add_argument("--interactive", action="store_true",
                        help="Open repeatable diagnostics after a hardware stage")
    parser.add_argument("--rate", type=int, choices=[320, 640], default=320,
                        help="ETROC link rate in Mbps (default: 320). Step 4 writes the FPGA ELINK_WIDTH for this rate and Step 5.3 sets the lpGBT receivers and ETROC serializers; "
                             "phase select and trigger delay settings are rate-specific")
    parser.add_argument("--softboot-retries", type=int, default=2,
                        help="After ETROC initialization, pulse softBoot (up to N times) on ETROCs whose controllerState is not 11 and re-read it; 0 disables (default: 2)")
    parser.add_argument("--lock-retries", type=int, nargs="?", const=1, default=0, metavar="N",
                        help="Step 6: for ETROCs whose E-links are not locked, softBoot those with controllerState != 11 and retry automatic bit alignment. Off by default; the bare flag retries once, --lock-retries N retries N times")
    parser.add_argument("--no-lock-scan", action="store_true",
                        help="Step 6: do not run an automatic EPRX phase scan on E-links that are still unlocked after recovery")
    parser.add_argument("--apply-phase", action="store_true",
                        help="Step 6: also apply the suggested phase (middle of the 5/5 lock window) to the scanned ETROCs and recheck all links; the EPRX groups stay in fixed-phase mode")
    parser.add_argument("--drop-unlocked", action="store_true",
                        help="In Step 6, drop ETROCs whose E-links are not locked from the run and continue with the rest")
    parser.add_argument("--skip-vtrx", action="store_true",
                        help="Still hard-reset the VTRx+ (DAQ GPIO8) but skip all VTRx+ I2C access, including its configuration in the optical-link step")
    parser.add_argument("--skip-high-power", action="store_true",
                        help="Do not set or verify ETROC high power mode (Step 5.2); ETROCs keep their current power mode")
    parser.add_argument("--trigger-bits", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--l1a-table", default=None, help="Per-ETROC L1Adelay table from menu 17: a JSON path or 'latest'; ETROCs not in it use --l1a-delay")
    parser.add_argument("--empty-slot-bcid", type=int, default=500, metavar="N",
                        help="ETROC emptySlotBCID used by the QInj stage and the delay scans (menus 15, 17). Default 500. 4095 is beyond the normal BCID range (0..3563), which disables the flashing trigger bit; cosmics runs do not write this register")
    parser.add_argument("--l1a-delay", type=int, default=501, help="ETROC pixel L1Adelay; distinct from FPGA trigger delay and FC input delay bits")
    parser.add_argument("--scan-selection", type=selection, help="Subset of initialized D/H to phase-scan; defaults to --selection")
    parser.add_argument("--phase-settings", type=json.loads, default={}, help='Explicit fixed phases, e.g. {"D3H1":4}; applied after initialization')
    parser.add_argument("--scan-output", type=Path, default=None)
    parser.add_argument("--print-records", action="store_true", help="Print full header/data/trailer records grouped by E-link")
    parser.add_argument("--fifo-reads", type=int, default=3, help="qinj stage: FIFO read passes after one QInj burst; does not send extra injections")
    parser.add_argument("--wrap", action="store_true", help="Let long output lines wrap in the terminal (default: lines are cut at the window edge)")
    parser.add_argument("--step", action="store_true", help="Pause for debugging after each completed hardware step; retry failed steps in the same session")
    return parser



CURRENT_STEP = "Startup"


def announce(title, purpose, expected):
    global CURRENT_STEP
    CURRENT_STEP = title
    print("\n" + "=" * 72, flush=True)
    print(f"[STEP] {title}", flush=True)
    print(f"Action: {purpose}", flush=True)
    print(f"Check:  {expected}", flush=True)
    print("=" * 72, flush=True)


def show_run_plan(args):
    print("\nPATHFINDER TEST - RUN PLAN", flush=True)
    print(f"Requested stage: {args.stage}")
    print(f"Mapping: {args.mapping}")
    print(f"Readout selection: {args.selection}")
    print(f"Trigger selection: {args.trigger_selection if args.trigger_selection is not None else args.selection}")
    print(f"Trigger combination: {args.trigger_logic.upper()}")
    print(f"KCU: {args.ip}; readout board: {args.rb_id}")
    print(f"BL/NW pixels: {args.pixels}; save BL/NW: {not args.no_save}; show BL/NW plots: {not args.no_plots}")
    print(f"BL/NW history: {args.blnw_db or 'pathfinder/results/blnw/baseline_history.sqlite'}; "
          + (f"load {args.blnw_load} (match by {args.blnw_match or ('name' if args.setup else 'slot')}, chips without data: {args.blnw_missing})"
             if args.blnw_load else "no --blnw-load: scan every selected chip"))
    print(f"Setup file: {args.setup or 'none'}" + (f"; run note: {args.note}" if args.note else ""))
    if args.stage == "preview":
        print("Offline preview only. No hardware initialization will run.")
    elif args.stage == "motherboard":
        print("Hardware configuration will run. Stop point: before ETROC initialization.")
    elif args.stage == "etroc-init":
        print("Hardware configuration will run. Stop point: right after ETROC initialization (Step 5).")
    elif args.stage == "etroc-power":
        print("Hardware configuration will run. Stop point: after ETROC communication/register checks and the high power mode step"
              + (" (high power mode skipped)." if args.skip_high_power else "."))
    else:
        print("Hardware configuration will run. Selected ETROC daughter boards must be connected.")
    if args.stage == "qinj":
        print(f"Includes a fresh BL/NW scan, trigger setup and QInj: {args.charge_fc} fC, count={args.qinj_count}.")
    if args.stage == "cosmics":
        if args.inject_count and args.inject_mode == "pattern":
            print(f"Cosmic run with {args.inject_count} single injections ({args.charge_fc} fC), evenly spaced, each with a different pixel pattern. "
                  f"All 256 pixels per chip get DAC = baseline + {args.offset} and self-trigger; acquisition runs {args.duration} s, new file every {args.chunk_seconds} s.")
        elif args.inject_count:
            print(f"Cosmic run with {args.inject_count} random single injections ({args.charge_fc} fC) on the 4 corner pixels of every ETROC. "
                  f"All 256 pixels per chip get DAC = baseline + {args.offset} and self-trigger; acquisition runs {args.duration} s, new file every {args.chunk_seconds} s.")
        else:
            print("Cosmic run: the QInj stage is SKIPPED (no injection, QInjEn=0 on all pixels). All 256 pixels per chip get "
                  f"DAC = baseline + {args.offset} and self-trigger; acquisition runs {args.duration} s, new file every {args.chunk_seconds} s.")
    print(f"Rate: {args.rate} Mbps; merged trigger bits: {args.trigger_bits}; pixel L1Adelay: {args.l1a_delay}; emptySlotBCID: {args.empty_slot_bcid}")
    print("Test stages run automatically; an interactive menu follows a hardware stage when --interactive is set.")
    print("On failure, the script stops. Partial hardware configuration may remain.", flush=True)



MENU_GROUPS = (
    ("Links", tuple(range(1, 14))),
    ("Trigger and Data", tuple(range(14, 23))),   # 21 sets QInj charge/offset, 22 acquires
    ("Monitoring", (23, 24, 25)),
)


def render_menu(actions, notes, footer, title):
    """Return the interactive menu as boxed, grouped lines (plain ASCII if the terminal is not UTF-8)."""
    utf = (getattr(sys.stdout, "encoding", None) or "").lower().startswith("utf")
    red, green, blue, yellow, cyan = tamalero_colors()
    tl, tr, bl, br, h, v, ml, mr = ("╭", "╮", "╰", "╯", "─", "│", "├", "┤") if utf else ("+", "+", "+", "+", "-", "|", "+", "+")
    rows = []   # (plain text, painted text)
    shown = set()
    for group, keys in MENU_GROUPS:
        items = [k for k in keys if str(k) in actions]
        if not items:
            continue
        rows.append((f" {group}", " " + cyan(group)))
        for k in items:
            shown.add(str(k))
            label = actions[str(k)][0] + notes.get(str(k), "")
            rows.append((f"   {k:>2}  {label}", f"   {green(f'{k:>2}')}  {label}"))
    for k in sorted(set(actions) - shown, key=int):      # anything not in a group
        label = actions[k][0] + notes.get(k, "")
        rows.append((f"   {int(k):>2}  {label}", f"   {green(f'{int(k):>2}')}  {label}"))
    width = max([len(p) for p, _ in rows] + [len(f) + 3 for f in footer] + [len(title) + 2, 50]) + 2
    def line(plain, painted=None):
        return f"{v}{painted if painted is not None else plain}{' ' * (width - len(plain))}{v}"
    out = [tl + h * width + tr, line(f" {title}", " " + title), ml + h * width + mr]
    out += [line(p, c) for p, c in rows]
    out.append(ml + h * width + mr)
    out += [line(f" {f}") for f in footer]
    out.append(bl + h * width + br)
    return out


def ask_qinj_settings(qinj_context):
    """Ask for charge (fC) and threshold offset (DAC codes); Enter keeps the current value."""
    charge, offset = qinj_context["charge_fc"], qinj_context["offset"]
    raw = input(f"Injected charge in fC, 1..32 [{charge}]: ").strip()
    new_charge = int(raw) if raw else charge
    raw = input(f"Threshold offset above baseline, DAC codes [{offset}]: ").strip()
    new_offset = int(raw) if raw else offset
    if not 1 <= new_charge <= 32:
        raise ValueError("Charge must be 1..32 fC")
    if not 0 <= new_offset <= 1023:
        raise ValueError("Offset must be 0..1023 DAC codes (the final DAC code must also stay within 0..1023)")
    return new_charge, new_offset


def remember_qinj(qinj_context, charge=None, offset=None):
    """Keep the new values for this menu and for later menu entries."""
    if charge is not None:
        qinj_context["charge_fc"] = QINJ_LIVE["charge_fc"] = charge
    if offset is not None:
        qinj_context["offset"] = QINJ_LIVE["offset"] = offset


def interactive_checks(kcu, rb, *, pathfinder_profile=False, mapping=None, chips=None, ids=None, qinj_context=None, output_dir=None, recovery=False, failed=False, blnw_results=None): 
    """Repeat diagnostics without reconstructing KCU or ReadoutBoard."""
    from pathfinder_control import (
        read_optical_link_status, monitor_optical_links,
        reset_optical_fec_counters,
        initialize_pathfinder_links,
    )

    actions = {
        "1": ("KCU Status", "READ ONLY", "Read KCU status, clocks and available E-link lock flags."),
        "2": ("Uplinks Status", "READ ONLY", "Read READY and FEC counters now and once per second for 10 seconds; counters are not reset."),
        "3": ("Reset FEC Counters", "WRITE HARDWARE", "Clear historical FEC counts on both uplinks."),
        "4": ("Configure Optical Links", "WRITE HARDWARE", "Apply the tested Pathfinder lpGBT/VTRx+ profile, clear FEC counts and verify for 10 seconds."),
    }
    if mapping is not None and chips:
        actions["9"] = ("Compare Links", "READ ONLY", "Compare initialized ETROCs side by side; no resets or configuration writes.")
        actions["12"] = ("Scan EPRX Phase Select", "WRITE HARDWARE", "Stop acquisition first. Scan selected D/H; restore phases, group modes and readout masks. Shared bitslip may realign other channels.")
        actions["13"] = ("Apply EPRX Phase Select", "WRITE HARDWARE", "Apply explicit phases to selected D/H and retain fixed group mode; restore readout masks afterwards.")
        actions["15"] = ("Scan Trigger Delay", "WRITE HARDWARE", "Requires prepared QInj. Scan FPGA delay with fixed pixel L1Adelay; restore FPGA delay and readout masks.")
        actions["17"] = ("Scan L1A Delay", "WRITE HARDWARE", "Requires prepared QInj. Scan pixel L1Adelay at the current FPGA trigger delay: per-value table, window width and a per-ETROC L1Adelay table; previous values are restored.")
        actions["16"] = ("Set Trigger Delay", "WRITE HARDWARE", "Set and verify FPGA TRIG_DLY_SEL; pixel L1Adelay is unchanged.")
        actions["22"] = ("Charge Injection Acquisition", "WRITE HARDWARE", "Reuse prepared thresholds/self-trigger. Use the current charge and offset (set them with menu 21) and the pulse count from the command line, acquire and save per-link records.")
        actions["18"] = ("Set L1A Delay", "WRITE HARDWARE", "Requires prepared QInj. Show the current pixel L1Adelay of every ETROC, then set and verify it on explicit ETROCs; the values are kept for later scans.")
        actions["21"] = ("Set QInj Charge and Threshold Offset", "WRITE HARDWARE", "Requires prepared QInj. Change the injected charge (QSel) and/or the threshold offset (DAC = baseline + offset) on the scanned pixels and read them back. No injection is sent.")
        actions["19"] = ("Scan FC Input Delay", "WRITE HARDWARE", "Scan 00/01/10/11 on one initialized ETROC using QInj; restore original FC bits even on failure.")
    if mapping is not None and rb is not None:
        actions["23"] = ("Read ADC Monitoring", "READ ONLY", "Configure mapped ADC channels, calibrate and read values. Missing daughter boards may show out-of-range readings.")
        actions["24"] = ("Check ADC Against Internal References", "READ ONLY", "Per lpGBT, no external connections: calibration gain/offset, internal supply monitors, driver conversion error, and TRIG hardware-differential vs subtraction. VDDMONENA is switched briefly and restored.")
        if chips:
            actions["25"] = ("Compare Pixel Settings and BL/NW", "READ ONLY", "Read back QInjEn/QSel/TDC/readout/DAC/L1Adelay of selected pixels and show the BL/NW baseline and noise next to them. Rows that differ from the others or have no baseline are flagged.")
        actions["8"] = ("Retry Direct I2C Reads", "READ ONLY", "Read mapped ETROC register 0 repeatedly, including chips not initialized yet. No reset/default configuration.")
        actions["5"] = ("Read Receiver Masks", "READ ONLY", "Read DAQ/TRIG disable masks without changing them.")
    if chips:
        actions["20"] = ("Set FC Input Delay", "WRITE HARDWARE", "Set and verify fcClkDelayEn/fcDataDelayEn on explicit targets; keep the requested settings.")
        actions["7"] = ("Rerun Bitslip and Check Links", "WRITE HARDWARE", "Rerun shared bitslip; report selected link status. Does not change masks.")
        actions["10"] = ("Check Link Rate", "READ ONLY", "Compare configured FPGA/lpGBT/ETROC rates.")
        actions["11"] = ("Set Link Rate", "WRITE HARDWARE", "Set FPGA, lpGBT receiver and ETROC link rate (320/640), then rerun bitslip. EPRX tracking mode is not changed here. Trigger delay may need to be found again.")
        actions["6"] = ("Enable Selected Readout Links", "WRITE HARDWARE", "Apply masks for initialized selected ETROCs; other receivers remain disabled.")
    if blnw_results is not None:
        actions["14"] = ("Plot BL/NW Results", "READ ONLY", "Plot current in-memory maps; full scans also show histograms. Close plot windows to return.")
    if kcu is None:
        actions.pop("1", None)
    if rb is None:
        for key in ("2", "3", "4"):
            actions.pop(key, None)
    if qinj_context is None:
        for key in ("15", "17", "18", "19", "21", "22"):
            actions.pop(key, None)
    while True:
        footer = []
        if recovery:
            footer.append("Enter / c   Continue (unavailable until this step passes)" if failed else "Enter / c   Continue to the next step")
            footer.append("r           Rerun the current step")
        footer.append("0           Exit (does not power down hardware)")
        notes = {} if pathfinder_profile else {"4": " (unavailable for this mapping)"}
        print()
        print("\n".join(render_menu(actions, notes, footer, "Interactive diagnostics - current hardware connection")))
        try:
            choice = input("Select an action: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[EXIT] Leaving diagnostics; hardware is not restored or powered down.")
            return
        if recovery and choice.lower() == "r":
            return "retry"
        if recovery and choice.lower() in ("", "c"):
            if failed:
                print("Step failed. Debug, then press r to retry; continuing is unavailable.")
                continue
            return "continue"
        if choice == "0":
            print("[EXIT] Leaving diagnostics; hardware is not powered down.")
            return
        if choice not in actions:
            print("[WARNING] Select one of the displayed action numbers.")
            continue
        if choice == "4" and not pathfinder_profile:
            print("[SKIPPED] This configuration profile is restricted to pathfinder_mapping.yaml.")
            continue
        title, kind, explanation = actions[choice]
        print(f"\n[START] {title}")
        print(f"[INFO] {explanation}")
        try:
            if choice == "1":
                kcu.status()
            elif choice == "2":
                monitor_optical_links(rb, seconds=10)
                print("[CHECK] A saturated counter at 65535 cannot demonstrate error-free operation.")
            elif choice == "3":
                reset_optical_fec_counters(rb)
            elif choice == "4":
                initialize_pathfinder_links(rb, monitor_seconds=10)
                print("[PASS] Optical configuration and verification completed.")
            elif choice == "9":
                from pathfinder_control import compare_etroc_links
                diag_chips = {**DROPPED_CHIPS, **chips}
                available = [i for i in (ids if ids is not None else chips) if i in chips]
                dropped_ids = [i for i in DROPPED_CHIPS if i not in chips]
                available_all = available + dropped_ids
                print("Initialized ETROCs:", ", ".join(available))
                if dropped_ids:
                    print("Dropped from this run (diagnostics still possible):", ", ".join(dropped_ids))
                raw = input("ETROC IDs separated by commas (Enter = all): ").strip()
                targets = list(dict.fromkeys(i.strip() for i in raw.split(",") if i.strip())) if raw else available_all
                if not targets or any(i not in available_all for i in targets):
                    print("[SKIPPED] Select only the IDs listed above.")
                    continue
                differences = input("Only differences? [y/N]: ").strip().lower() in ("y", "yes")
                compare_etroc_links(rb, mapping, diag_chips, targets, only_differences=differences)
            elif choice == "12":
                from pathfinder_control import expand_selection, scan_etroc_phases
                raw = input('ETROC IDs to scan, e.g. D3H1, D3H2 (Enter = all initialized; JSON such as {"3":[1]} also works): ').strip()
                if raw.startswith("{"):
                    selected = selection(raw)
                else:
                    names = [i.strip().upper() for i in raw.replace(",", " ").split()] or list(chips)
                    selected = {}
                    for name in names:
                        match = re.fullmatch(r"D(\d+)H(\d+)", name)
                        if not match:
                            raise ValueError(f"Use IDs like D3H1, got {name!r}")
                        selected.setdefault(int(match.group(1)), []).append(int(match.group(2)))
                targets = expand_selection(mapping, selected)
                diag_chips = {**DROPPED_CHIPS, **chips}
                if any(i not in diag_chips for i in targets):
                    raise ValueError("All scan targets must already be initialized")
                extra = [i for i in targets if i not in chips]
                if extra:
                    print(f"[INFO] Dropped ETROCs {extra}: their receivers are enabled only for this scan.")
                with temporary_readout_selection(rb, mapping, list(chips) + extra):
                    saved = set_fixed_phase_groups(rb, mapping, targets)
                    try:
                        scan_etroc_phases(rb, mapping, diag_chips, selected, output_dir=results_path("phase_scan", output_dir))
                    finally:
                        restore_phase_groups(saved)
            elif choice == "13":
                from pathfinder_control import apply_etroc_phases
                settings = json.loads(input('Phase settings JSON, e.g. {"D3H1":4,"D2H3":5}: ').strip())
                diag_chips = {**DROPPED_CHIPS, **chips}
                if not isinstance(settings, dict) or not settings or any(
                    i not in diag_chips or type(p) is not int or not 0 <= p <= 14 for i, p in settings.items()
                ):
                    raise ValueError("Use initialized IDs with integer phases 0..14")
                extra = [i for i in settings if i not in chips]
                with temporary_readout_selection(rb, mapping, list(chips) + extra):
                    saved = set_fixed_phase_groups(rb, mapping, list(settings))
                    try:
                        result = apply_etroc_phases(rb, mapping, diag_chips, settings)
                        print(result)
                    except BaseException:
                        restore_phase_groups(saved)
                        raise
                print("Applied phases and fixed group modes retained; inspect lock results above.")
            elif choice == "15":
                if qinj_context is None:
                    print("[SKIPPED] Run --stage qinj --interactive first: thresholds, injection and self-trigger must be prepared.")
                    continue
                from pathfinder_control import scan_trigger_delay
                start = int(input("Start delay [455]: ").strip() or "455")
                stop = int(input("Stop delay, inclusive [495]: ").strip() or "495") + 1
                latency = qinj_context.get("l1a_delay", 501)   # from --l1a-delay (default 501)
                count = qinj_context["qinj_count"]   # from --qinj-cnt (default 1)
                if not 0 <= start < stop <= 512 or not 0 <= latency <= 511 or count < 1:
                    raise ValueError("Invalid delay range, L1Adelay or pulse count")
                with temporary_readout_selection(rb, mapping, list(chips)):
                    report = scan_trigger_delay(rb, chips, mapping, scan_pixels=qinj_context["pixels"],
                                                delays=range(start, stop), l1a_delay=latency, qinj_count=count,
                                                empty_slot_bcid=qinj_context.get("empty_slot_bcid", 500))
                save_diagnostic(results_path("trigger_delay", output_dir), "interactive_trigger_delay", report)
                if L1A_TABLE:
                    with temporary_readout_selection(rb, mapping, list(chips)):
                        apply_l1a_table(chips, qinj_context["pixels"], L1A_TABLE, latency)
                    print("Scan used one L1Adelay for all ETROCs; the per-ETROC L1Adelay table was written back.")
                else:
                    print("Pixel L1Adelay remains at the requested value; FPGA trigger delay restored. No best delay applied.")
            elif choice == "17":
                if qinj_context is None:
                    print("[SKIPPED] Run --stage qinj --interactive first: thresholds, injection and self-trigger must be prepared.")
                    continue
                from pathfinder_control import scan_l1a_delay, summarize_l1a_scan
                default = qinj_context.get("l1a_delay", 501)
                lo_default, hi_default = 491, 511
                start = int(input(f"Start L1Adelay [{lo_default}]: ").strip() or lo_default)
                stop = int(input(f"Stop L1Adelay, inclusive [{hi_default}]: ").strip() or hi_default)
                count = qinj_context["qinj_count"]   # from --qinj-cnt
                if not 0 <= start <= stop <= 511 or count < 1:
                    raise ValueError("Invalid L1Adelay range or pulse count")
                node = f"READOUT_BOARD_{rb.rb}.TRIG_DLY_SEL"
                trig_dly = kcu.read_node(node)
                trig_dly = int(trig_dly.value() if hasattr(trig_dly, "value") else trig_dly)
                pixels = qinj_context["pixels"]
                scan_chips = ask_scan_chips(chips)
                print(f"FPGA TRIG_DLY_SEL is {trig_dly} (not changed); scanning L1Adelay {start}..{stop} on {', '.join(scan_chips)}")
                with temporary_readout_selection(rb, mapping, list(scan_chips)):
                    scan = scan_l1a_delay(rb, scan_chips, mapping, scan_pixels=pixels, delays=range(start, stop + 1),
                                          qinj_count=count, restore=default,
                                          empty_slot_bcid=qinj_context.get("empty_slot_bcid", 500))
                    apply_l1a_table(chips, pixels, L1A_TABLE, default)   # back to the values in use before the scan
                per_etroc = summarize_l1a_scan(scan, mapping, scan_chips)
                table = {i: v["best"] for i, v in per_etroc.items() if v["best"] is not None}
                print(f"\n{'ETROC':<8}{'peak':>6}  {'half-max window':<16}{'width':>6}{'L1Adelay':>10}{'headers':>9}{'trailers':>10}")
                for identity, v in per_etroc.items():
                    window = f"{v['window'][0]}..{v['window'][1]}" if v["window"] else "-"
                    width = v["window"][1] - v["window"][0] + 1 if v["window"] else "-"
                    print(f"{identity:<8}{v['peak']:>6}  {window:<16}{width:>6}{(v['best'] if v['best'] is not None else 'no data'):>10}{v['headers']:>9}{v['trailers']:>10}")
                by_daughter = {}
                for identity, v in per_etroc.items():
                    d = identity.split("H")[0]
                    g = by_daughter.setdefault(d, {"etrocs": 0, "with_data": 0, "peak": 0, "headers": 0, "trailers": 0})
                    g["etrocs"] += 1
                    g["with_data"] += v["best"] is not None
                    g["peak"] += v["peak"]
                    g["headers"] += v["headers"]
                    g["trailers"] += v["trailers"]
                print(f"\n{'Daughter':<10}{'ETROCs':>7}{'with data':>11}{'peak data':>11}{'headers':>9}{'trailers':>10}")
                for d, g in by_daughter.items():
                    print(f"{d:<10}{g['etrocs']:>7}{g['with_data']:>11}{g['peak']:>11}{g['headers']:>9}{g['trailers']:>10}")
                missing = [i for i in scan_chips if i not in table]
                if missing:
                    print(f"[WARNING] No data from: {', '.join(missing)}; they are left out of the table.")
                    for i in missing:
                        h = per_etroc[i]["headers"]
                        print(f"  {i}: {h} headers over the whole scan -> "
                              + ("packets arrive, but no data words (check QInj/pixel setup)" if h else "no packets at all (check L1A/FC delivery and link lock)"))
                report = {"trig_dly_sel": trig_dly, "qinj_count": count, "range": [start, stop], "l1a_default": default,
                          "scanned": list(scan_chips), "table": table, "per_etroc": per_etroc, "scan": scan}
                path = save_diagnostic(results_path("l1a_delay", output_dir), "l1a_delay", report)
                print(f"Use at startup: --l1a-table {path}   (or --l1a-table latest). Built at TRIG_DLY_SEL={trig_dly}.")
                if table and input("Apply this table to the scanned pixels now? [y/N]: ").strip().lower() in ("y", "yes"):
                    for identity in scan_chips:
                        L1A_TABLE.pop(identity, None)       # scanned ETROCs get the new value (or the default if no data)
                    L1A_TABLE.update(table)                 # ETROCs that were not scanned keep their entry
                    with temporary_readout_selection(rb, mapping, list(chips)):
                        apply_l1a_table(chips, pixels, L1A_TABLE, default)
                    print("Applied: " + ", ".join(f"{i}={v}" for i, v in L1A_TABLE.items()))
                else:
                    print("Table not applied; pixels keep their previous L1Adelay.")
            elif choice == "16":
                value = int(input("FPGA trigger delay (0..511): ").strip())
                if not 0 <= value <= 511:
                    raise ValueError("Trigger delay must be in 0..511")
                node = f"READOUT_BOARD_{rb.rb}.TRIG_DLY_SEL"
                old = kcu.read_node(node)
                old = int(old.value() if hasattr(old, "value") else old)
                try:
                    kcu.write_node(node, value)
                    actual = kcu.read_node(node)
                    actual = int(actual.value() if hasattr(actual, "value") else actual)
                    if actual != value:
                        raise RuntimeError(f"Trigger delay readback mismatch: {actual}")
                except BaseException:
                    kcu.write_node(node, old)
                    raise
                print(f"TRIG_DLY_SEL: {old} -> {actual}; L1Adelay unchanged")
            elif choice == "18":
                if qinj_context is None:
                    print("[SKIPPED] Run --stage qinj --interactive first: the scanned pixels come from the BL/NW result.")
                    continue
                pixels = qinj_context["pixels"]
                def show_l1a_values():
                    print("Current L1Adelay (scanned pixels):")
                    for identity, etroc in chips.items():
                        row, col = pixels[0]
                        value = int(etroc.rd_reg("L1Adelay", row=row, col=col))
                        print(f"  {identity}: {value}" + ("  (table)" if identity in L1A_TABLE else ""))
                show_l1a_values()
                raw = input("ETROC IDs, e.g. D0H1, D0H2 (Enter = all initialized): ").strip()
                names = [i.strip().strip("\"'").upper() for i in raw.replace(",", " ").split() if i.strip().strip("\"'")] or list(chips)
                if any(i not in chips for i in names):
                    raise ValueError("Use initialized ETROC IDs")
                value = int(input("L1Adelay (0..511): ").strip())
                if not 0 <= value <= 511:
                    raise ValueError("L1Adelay must be in 0..511")
                for identity in names:
                    for row, col in pixels:
                        chips[identity].wr_reg("L1Adelay", value, row=row, col=col, broadcast=False)
                    row, col = pixels[0]
                    got = int(chips[identity].rd_reg("L1Adelay", row=row, col=col))
                    if got != value:
                        raise RuntimeError(f"{identity}: L1Adelay readback {got} != {value}")
                    L1A_TABLE[identity] = value
                show_l1a_values()
            elif choice in ("19", "22"):
                if qinj_context is None or "acquire" not in qinj_context:
                    print("[SKIPPED] Use --stage qinj --step --interactive to prepare thresholds, self-trigger and QInj first.")
                    continue
                target = None
                if choice == "19":
                    print("Initialized ETROCs:", ", ".join(chips))
                    target = input("FC scan target, e.g. D5H1: ").strip()
                    if target not in chips:
                        raise ValueError("FC target must already be initialized")
                count = qinj_context["qinj_count"]       # set with --qinj-cnt on the command line
                charge, offset = qinj_context["charge_fc"], qinj_context["offset"]   # change them with menu 21
                print(f"QInj charge={charge} fC, threshold offset={offset}, pulses={count} (current values; change with menu 21)")
                reads = int(input("FIFO read passes [3]: ").strip() or "3")
                records = input("Print complete records by E-link? [y/N]: ").strip().lower() in ("y", "yes")
                if count < 1 or reads < 1:
                    raise ValueError("Pulse count and read passes must be positive")
                def acquire():
                    return qinj_context["acquire"](charge, count, reads, records)
                with temporary_readout_selection(rb, mapping, list(chips)):
                    if choice == "22":
                        report = acquire()
                        save_diagnostic(results_path("qinj", output_dir), "interactive_qinj", report)
                    else:
                        run_fc_scan(chips, target, acquire, output_dir)
            elif choice == "21":
                if qinj_context is None or qinj_context.get("set_offset") is None:
                    print("[SKIPPED] Use --stage qinj --step --interactive to prepare thresholds, self-trigger and QInj first.")
                    continue
                charge, offset = ask_qinj_settings(qinj_context)
                if offset != qinj_context["offset"]:
                    qinj_context["set_offset"](offset)
                    remember_qinj(qinj_context, offset=offset)
                if charge != qinj_context["charge_fc"]:
                    qinj_context["set_charge"](charge)
                    remember_qinj(qinj_context, charge=charge)
                print(f"QInj settings now: charge={qinj_context['charge_fc']} fC, threshold offset={qinj_context['offset']}. No injection sent.")
            elif choice == "14":
                show_blnw_plots(blnw_results, mapping)
            elif choice == "23":
                if "adc_monitoring" not in mapping:
                    print("No adc_monitoring section in this mapping.")
                else:
                    from pathfinder_control import configure_adc_mapping
                    for bank, entries in configure_adc_mapping(rb, mapping).items():
                        if not entries:
                            continue
                        lp = rb.DAQ_LPGBT if bank == "daq" else rb.TRIG_LPGBT
                        print(f"{bank.upper()} ADC monitoring:")
                        lp.calibrate_adc()
                        lp.read_adcs(check=True, strict_limits=False)
                    print("ADC read complete; review individual values and limits.")
            elif choice == "25":
                from pathfinder_control import compare_pixel_settings, print_pixel_settings
                available = [i for i in (ids if ids is not None else chips) if i in chips]
                print("Initialized ETROCs:", ", ".join(available))
                names = [i.strip().strip("\"'") for i in input("ETROC IDs [all, or e.g. D0H1,D0H3]: ").split(",") if i.strip().strip("\"'")] or available
                if any(i not in chips for i in names):
                    raise ValueError("Use initialized ETROC IDs")
                default_pixels = list(blnw_results["pixels"]) if blnw_results and blnw_results.get("pixels") else [(r, c) for r in (0, 15) for c in (0, 15)]
                raw = input(f"Pixels as row,col;row,col [default {default_pixels}]: ").strip()
                pixels = [tuple(int(x) for x in part.split(",")) for part in raw.split(";") if part.strip()] if raw else default_pixels
                if blnw_results is None:
                    print("[INFO] No BL/NW result in memory; baseline and NW columns are left empty.")
                print_pixel_settings(compare_pixel_settings(chips, names, pixels, blnw_results))
            elif choice == "24":
                from pathfinder_control import adc_reference_check, print_adc_reference_check
                reads = int(input("Reads per channel [20]: ").strip() or "20")
                if not 5 <= reads <= 500:
                    raise ValueError("Reads must be 5..500")
                report = adc_reference_check(rb, reads)
                print_adc_reference_check(report)
                save_diagnostic(results_path("adc", output_dir), "adc_reference", report)
            elif choice == "20":
                show_fc_settings(chips)
                names = [i.strip().strip("\"'") for i in input('ETROC IDs, e.g. "D0H0", "D0H1": ').split(",") if i.strip().strip("\"'")]
                pair = input("FC clk/data: 00, 01 or 10: ").strip()
                if not names or any(i not in chips for i in names) or pair not in ("00", "01", "10"):
                    raise ValueError("Use initialized IDs and one of 00/01/10")
                set_fc_settings(chips, names, tuple(map(int, pair)))
                show_fc_settings(chips)
            elif choice == "8":
                from pathfinder_control import expand_selection
                selected = selection(input('I2C selection JSON, e.g. {"5":"all"}: ').strip())
                targets = expand_selection(mapping, selected)
                repeats = int(input("Read repetitions [3]: ").strip() or "3")
                if not 1 <= repeats <= 100:
                    raise ValueError("Repetitions must be 1..100")
                probe_i2c(rb, mapping, targets, repeats)
            elif choice == "7":
                from pathfinder_control import check_links
                rb.rerun_bitslip()
                print(check_links(rb, mapping, list(chips)))
            elif choice == "5":
                for bank, suffix in (("daq", ""), ("trig", "_SLAVE")):
                    if bank in mapping["lpgbts"]:
                        node = f"READOUT_BOARD_{rb.rb}.ETROC_DISABLE{suffix}"
                        print(node, rb.kcu.read_node(node))
            elif choice == "10":
                from pathfinder_control import check_link_rate
                check_link_rate(rb, chips, mapping=mapping)
            elif choice == "11":
                from pathfinder_control import set_link_rate, configure_readout_links, check_links
                import time
                rate = input("Link rate [320/640]: ").strip()
                if rate not in ("320", "640"):
                    raise ValueError("Use 320 or 640")
                set_link_rate(rb, chips, mbps=int(rate))
                configure_readout_links(rb, mapping, list(chips))
                rb.rerun_bitslip()
                time.sleep(1.0)
                print(check_links(rb, mapping, list(chips)))
            elif choice == "6":
                from pathfinder_control import configure_readout_links
                print(configure_readout_links(rb, mapping, list(chips)))
            if choice != "4":
                print("[DONE] Operation completed. Review the readings above; this is not an automatic pass verdict.")
        except KeyboardInterrupt:
            print("\n[STOPPED] Action interrupted. Partial configuration may remain; no rollback performed.")
        except Exception as exc:
            import traceback
            print(f"[FAILED] {title}: {type(exc).__name__}: {exc}")
            print("[INFO] No automatic rollback performed. Review before retrying.")
            traceback.print_exc()
        print("[MENU] Returning to action selection.")


from contextlib import contextmanager


def ask_scan_chips(chips):
    """Ask which initialized ETROCs a delay scan should use (Enter = all). Returns {id: etroc}."""
    raw = input("ETROC IDs to scan, e.g. D0H3 or D0H1, D0H3 (Enter = all initialized): ").strip()
    if not raw:
        return dict(chips)
    names = list(dict.fromkeys(i.upper() for i in raw.replace(",", " ").split()))
    unknown = [n for n in names if n not in chips]
    if unknown:
        raise ValueError(f"Not initialized in this run: {', '.join(unknown)} (initialized: {', '.join(chips)})")
    print(f"Scanning only: {', '.join(names)}. The other ETROCs keep their L1Adelay and their receivers stay masked during the scan.")
    return {n: chips[n] for n in names}


@contextmanager
def temporary_readout_selection(rb, mapping, targets):
    """Enable initialized targets for diagnostics, restoring exact original masks."""
    from pathfinder_control import check_links, configure_readout_links
    nodes = [f"READOUT_BOARD_{rb.rb}.ETROC_DISABLE"]
    if "trig" in mapping["lpgbts"]:
        nodes.append(f"READOUT_BOARD_{rb.rb}.ETROC_DISABLE_SLAVE")
    def integer(v):
        return int(v.value() if hasattr(v, "value") else v)
    saved = {node: integer(rb.kcu.read_node(node)) for node in nodes}
    try:
        configure_readout_links(rb, mapping, targets)
        # The shared bitslip realigns every channel, so it is rerun only when a selected link is not locked.
        try:
            already_locked = bool(targets) and all(item["all_locked"] for item in check_links(rb, mapping, list(targets)).values())
        except Exception:
            already_locked = False              # cannot tell: realign, as before
        if already_locked:
            print("[INFO] Selected links are already locked; bitslip not rerun.", flush=True)
        else:
            rb.rerun_bitslip()
        yield
    finally:
        errors = []
        for node, value in saved.items():
            try:
                rb.kcu.write_node(node, value)
                if integer(rb.kcu.read_node(node)) != value:
                    raise RuntimeError("mask restoration readback mismatch")
            except Exception as exc:
                errors.append(f"{node}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))


def suggest_phase(rows):
    """Middle of the longest run of consecutive phases that locked 5/5. Returns (phase, run) or (None, [])."""
    good = [r["phase"] for r in rows if r["locked_samples"] == len(r["samples"]) and r["samples"]]
    runs, run = [], []
    for phase in sorted(good):
        if run and phase == run[-1] + 1:
            run.append(phase)
        else:
            run = [phase]
            runs.append(run)
    if not runs:
        return None, []
    best = max(runs, key=len)
    return best[len(best) // 2], best


def auto_phase_recover(rb, mapping, chips, ids, apply=False, output_dir=None):
    """EPRX phase scan of the given (unlocked) ETROCs, suggesting the middle of the longest 5/5 lock run.

    The EPRX groups are switched to fixed phase for the scan. With apply=False they are restored
    afterwards and nothing else changes. With apply=True the suggested phases are written and the
    groups stay in fixed-phase mode (all four E-links of a group share TRACKMODE, so the other
    E-links in those groups lose automatic tracking: recheck all links afterwards).
    Returns {identity: {"candidates", "run", "suggested", "applied"}}.
    """
    from pathfinder_control import scan_etroc_phases, apply_etroc_phases
    selection_dict = {}
    for identity in ids:
        d, h = map(int, re.fullmatch(r"D(\d+)H(\d+)", identity).groups())
        selection_dict.setdefault(d, []).append(h)
    saved = set_fixed_phase_groups(rb, mapping, ids)
    keep_fixed = False
    try:
        report = scan_etroc_phases(rb, mapping, chips, selection_dict, output_dir=output_dir)
        summary = {}
        for identity in ids:
            item = report["results"].get(identity, {})
            phase, run = suggest_phase(item.get("rows", []))
            summary[identity] = {"candidates": item.get("candidates", []), "run": run,
                                 "suggested": phase, "applied": False}
            if phase is None:
                print(f"{identity}: no phase locked 5/5")
            else:
                note = "" if len(run) >= 3 else " (narrow window, treat with care)"
                print(f"{identity}: lock window {run[0]}..{run[-1]} ({len(run)} phases), suggested phase {phase}{note}")
        chosen = {i: v["suggested"] for i, v in summary.items() if v["suggested"] is not None}
        if apply and chosen:
            keep_fixed = True
            apply_etroc_phases(rb, mapping, chips, chosen)
            for identity in chosen:
                summary[identity]["applied"] = True
    finally:
        if not keep_fixed:
            restore_phase_groups(saved)
    return summary


def restore_phase_groups(saved):
    errors = []
    for lp, node, value in saved:
        try:
            lp.wr_reg(node, value)
            if int(lp.rd_reg(node)) != value:
                raise RuntimeError("TRACKMODE restore mismatch")
        except Exception as exc:
            errors.append(f"{node}: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))


def set_fixed_phase_groups(rb, mapping, ids):
    from pathfinder_control import build_elinks
    targets = {}
    for identity in ids:
        for bank, links in build_elinks(mapping, identity).items():
            for elink in links:
                targets[bank, elink // 4] = getattr(rb, "DAQ_LPGBT" if bank == 0 else "TRIG_LPGBT")
    saved = [(lp, f"LPGBT.RWF.EPORTRX.EPRX{group}TRACKMODE",
              int(lp.rd_reg(f"LPGBT.RWF.EPORTRX.EPRX{group}TRACKMODE")))
             for (bank, group), lp in targets.items()]
    try:
        for lp, node, old in saved:
            print(f"{node}: {old} -> 0 (shared by four EPRX inputs)")
            lp.wr_reg(node, 0)
            if int(lp.rd_reg(node)) != 0:
                raise RuntimeError("TRACKMODE fixed-mode readback mismatch")
    except BaseException:
        restore_phase_groups(saved)
        raise
    return saved


RESULTS_ROOT = None   # set in main: <repo>/pathfinder/results
DROPPED_CHIPS = {}    # ETROC id -> ETROC object dropped from this run (kept only for interactive diagnostics)
QINJ_LIVE = {}        # charge_fc / offset changed from the interactive menu (kept when the menu is re-entered)
L1A_TABLE = {}        # ETROC id -> pixel L1Adelay (from --l1a-table or an applied L1A scan); others use --l1a-delay


def apply_l1a_table(chips, pixels, table, default):
    """Write L1Adelay on the given pixels: table[id] if present, else default. Verified by readback."""
    for identity, etroc in chips.items():
        value = table.get(identity, default)
        for row, col in pixels:
            etroc.wr_reg("L1Adelay", value, row=row, col=col, broadcast=False)
        row, col = pixels[0]
        got = int(etroc.rd_reg("L1Adelay", row=row, col=col))
        if got != value:
            raise RuntimeError(f"{identity}: L1Adelay readback {got} != written {value}")


def load_l1a_table(spec, folder):
    """Load a per-ETROC L1Adelay table from a scan JSON: a path or 'latest' (newest usable file in folder)."""
    if spec == "latest":
        paths = sorted(Path(folder).glob("l1a_delay_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    else:
        paths = [Path(spec).expanduser()]
    problems = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            table = {str(k): int(v) for k, v in data["table"].items()}
            if not table or any(not 0 <= v <= 511 for v in table.values()):
                raise ValueError("table is empty or has values outside 0..511")
            return path, data.get("trig_dly_sel"), table
        except Exception as exc:
            problems.append(f"{path.name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No usable L1Adelay table. " + ("; ".join(problems) if problems else f"No l1a_delay_*.json in {folder}"))


def results_path(kind, override=None):
    """Folder for saved results: --scan-output if given, else <repo>/pathfinder/results/<kind> (like BL/NW)."""
    if override:
        return Path(override)
    return (RESULTS_ROOT if RESULTS_ROOT is not None else Path("diagnostic_results")) / kind


RUN_DIGITS = 4


def new_cosmic_run_folder(base):
    """Create base/run_<NNNN>_<UTC time>/ for the next run number and return (number, folder).

    The last number is kept in base/last_run_number, so a number is never used twice even when run
    folders are moved away. The highest run_<NNNN>_* folder still in base is also checked, so a lost or
    stale counter file cannot make the number go backwards. Failed and aborted runs keep their number.
    """
    from datetime import datetime, timezone
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    counter = base / "last_run_number"
    last = 0
    if counter.exists():
        text = counter.read_text(encoding="utf-8").strip()
        if text.isdigit():
            last = int(text)
        else:
            print(f"[WARNING] {counter} does not hold a run number ({text!r}); using the run folders only", flush=True)
    for path in base.glob("run_*"):
        match = re.match(r"run_(\d+)_", path.name)
        if match and path.is_dir():
            last = max(last, int(match.group(1)))
    number = last + 1
    while True:
        folder = base / f"run_{number:0{RUN_DIGITS}d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    counter.write_text(f"{number}\n", encoding="utf-8")
    return number, folder


def save_diagnostic(folder, name, report):
    from datetime import datetime, timezone
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved: {path.resolve()}")
    return path


def configure_pixels_broadcast(chips, blnw_results, *, offset, l1a_delay, l1a_table, toa_range, tot_range, cal_range, status=print):
    """Configure all 256 pixels of every chip with chip-wide (broadcast) writes; only DAC is written per pixel.

    Same registers and values as the per-pixel Step 8, written in a safe order per chip:
      1. broadcast: all pixels off (enable_TDC=0, disDataReadout=1, disTrigPath=1)
      2. per pixel: DAC = baseline + offset (pixels still off); every code is checked (0..1023) before the first write
      3. broadcast: workMode, QInjEn=0, trigger/data windows, L1Adelay, then pixels on
      4. per pixel with no baseline: switched off again
      5. read back a few pixels (and one disabled pixel, if any); mismatch raises
    Returns (applied, skipped) in the same shape as configure_thresholds.
    """
    scan_pixels = list(blnw_results["pixels"])
    if len(set(scan_pixels)) != 256:
        raise ValueError(f"Broadcast configuration needs BL/NW for all 256 pixels (got {len(set(scan_pixels))}); use --blnw all")
    corners = [(0, 0), (0, 15), (15, 0), (15, 15)]
    applied_all, skipped_all = {}, {}
    for identity, etroc in chips.items():
        plan, skipped = {}, []
        for row, col in scan_pixels:
            baseline = blnw_results["baseline"][identity][(row, col)]
            if baseline is None:
                skipped.append((row, col))
                continue
            dac = baseline + offset
            if not 0 <= dac <= 1023:
                raise ValueError(f"{identity} pixel ({row},{col}): baseline {baseline} + offset {offset} = {dac} is outside 0..1023; nothing written")
            plan[(row, col)] = {"baseline": baseline, "dac": dac}
        delay = l1a_table.get(identity, l1a_delay)

        etroc.wr_reg("enable_TDC", 0, broadcast=True)
        etroc.wr_reg("disDataReadout", 1, broadcast=True)
        etroc.wr_reg("disTrigPath", 1, broadcast=True)
        for (row, col), item in plan.items():
            etroc.wr_reg("DAC", item["dac"], row=row, col=col, broadcast=False)
        etroc.wr_reg("workMode", 0, broadcast=True)
        etroc.wr_reg("QInjEn", 0, broadcast=True)
        etroc.set_trigger_TH("TOA", lower=toa_range[0], upper=toa_range[1], broadcast=True)
        etroc.set_trigger_TH("TOT", lower=tot_range[0], upper=tot_range[1], broadcast=True)
        etroc.set_trigger_TH("Cal", lower=cal_range[0], upper=cal_range[1], broadcast=True)
        etroc.set_data_TH("TOA", lower=toa_range[0], upper=toa_range[1], broadcast=True)
        etroc.set_data_TH("TOT", lower=tot_range[0], upper=tot_range[1], broadcast=True)
        etroc.set_data_TH("Cal", lower=cal_range[0], upper=cal_range[1], broadcast=True)
        etroc.wr_reg("L1Adelay", delay, broadcast=True)
        etroc.wr_reg("enable_TDC", 1, broadcast=True)
        etroc.wr_reg("disDataReadout", 0, broadcast=True)
        etroc.wr_reg("disTrigPath", 0, broadcast=True)
        for row, col in skipped:
            etroc.wr_reg("enable_TDC", 0, row=row, col=col, broadcast=False)
            etroc.wr_reg("disDataReadout", 1, row=row, col=col, broadcast=False)
            etroc.wr_reg("disTrigPath", 1, row=row, col=col, broadcast=False)

        bad = []
        checks = [px for px in corners if px in plan] or list(plan)[:4]
        for row, col in checks:
            expected = {"DAC": plan[(row, col)]["dac"], "enable_TDC": 1, "disDataReadout": 0, "disTrigPath": 0,
                        "workMode": 0, "QInjEn": 0, "L1Adelay": delay}
            for name, want in expected.items():
                got = int(etroc.rd_reg(name, row=row, col=col))
                if got != want:
                    bad.append(f"({row},{col}) {name}: wrote {want}, read {got}")
        for row, col in skipped[:1]:
            for name, want in (("enable_TDC", 0), ("disDataReadout", 1), ("disTrigPath", 1)):
                got = int(etroc.rd_reg(name, row=row, col=col))
                if got != want:
                    bad.append(f"({row},{col}) {name} (no baseline, must stay off): wrote {want}, read {got}")
        if bad:
            raise RuntimeError(f"{identity}: broadcast configuration readback mismatch: " + "; ".join(bad[:8]))
        status(f"{identity}: broadcast configuration applied to {len(plan)} pixels "
               f"(offset={offset}, L1Adelay={delay}), {len(skipped)} left off (no baseline); readback OK on {len(checks)} pixels", "warning" if skipped else "success")
        applied_all[identity], skipped_all[identity] = plan, skipped
    return applied_all, skipped_all


# 4 x 7 letters for the text patterns (each string is one row, '#' = pixel on)
FONT_4X7 = {
    "A": [".##.", "#..#", "#..#", "####", "#..#", "#..#", "#..#"],
    "C": [".###", "#...", "#...", "#...", "#...", "#...", ".###"],
    "E": ["####", "#...", "#...", "###.", "#...", "#...", "####"],
    "F": ["####", "#...", "#...", "###.", "#...", "#...", "#..."],
    "L": ["#...", "#...", "#...", "#...", "#...", "#...", "####"],
    "M": ["#..#", "####", "####", "#..#", "#..#", "#..#", "#..#"],
    "N": ["#..#", "##.#", "##.#", "#.##", "#.##", "#..#", "#..#"],
    "O": [".##.", "#..#", "#..#", "#..#", "#..#", "#..#", ".##."],
    "R": ["###.", "#..#", "#..#", "###.", "#.#.", "#..#", "#..#"],
    "S": [".###", "#...", "#...", ".##.", "...#", "...#", "###."],
    "T": ["####", ".##.", ".##.", ".##.", ".##.", ".##.", ".##."],
    "U": ["#..#", "#..#", "#..#", "#..#", "#..#", "#..#", ".##."],
}


# 4 x 6 letters for the two-line words (they must fit in rows 1..14: 6 + 2 + 6 rows)
FONT_4X6 = {
    "A": [".##.", "#..#", "####", "#..#", "#..#", "#..#"],
    "C": [".###", "#...", "#...", "#...", "#...", ".###"],
    "E": ["####", "#...", "###.", "#...", "#...", "####"],
    "F": ["####", "#...", "###.", "#...", "#...", "#..."],
    "L": ["#...", "#...", "#...", "#...", "#...", "####"],
    "N": ["#..#", "##.#", "##.#", "#.##", "#.##", "#..#"],
    "O": [".##.", "#..#", "#..#", "#..#", "#..#", ".##."],
    "R": ["###.", "#..#", "###.", "#.#.", "#..#", "#..#"],
    "T": ["####", ".##.", ".##.", ".##.", ".##.", ".##."],
}


def text_pixels(lines, size=16, top=None, font=FONT_4X7, gap=1):
    """Pixels of 1 to 2 text lines (letters 4 columns wide, 1 column apart), centred on the size x size array.

    top = first row (centred if not given), font = FONT_4X7 or FONT_4X6, gap = empty rows between the lines.
    """
    glyph_height = len(next(iter(font.values())))
    height = glyph_height * len(lines) + gap * (len(lines) - 1)
    top = (size - height) // 2 if top is None else top
    pixels = set()
    for line_index, line in enumerate(lines):
        width = 4 * len(line) + (len(line) - 1)
        left = (size - width) // 2
        for letter_index, letter in enumerate(line):
            for r, glyph_row in enumerate(font[letter]):
                for c, ch in enumerate(glyph_row):
                    if ch == "#":
                        pixels.add((top + line_index * (glyph_height + gap) + r, left + letter_index * 5 + c))
    return pixels


def make_inject_patterns():
    """Ten patterns on the 16x16 pixel array for --inject-mode pattern: list of (name, set of (row, col)).

    The ETROC pixel numbering starts at the bottom right: (row 0, col 0) is the bottom-right pixel and
    (15, 15) the top-left one. The patterns are designed as they are seen (row 0 of the drawing at the top, left to
    right) and turned into (row, col) at the end, so that the text reads correctly when looked at in that orientation.
    """
    n = 16
    centre = (n - 1) / 2.0
    grid = [(r, c) for r in range(n) for c in range(n)]

    def dist(r, c):
        return ((r - centre) ** 2 + (c - centre) ** 2) ** 0.5

    face = {(r, c) for r, c in grid if 6.5 <= dist(r, c) <= 7.6}
    eyes = {(r, c) for r in (4, 5) for c in (4, 5, 10, 11)}
    mouth = {(10, 4), (10, 11), (11, 5), (11, 10), (12, 6), (12, 7), (12, 8), (12, 9)}
    drawn = [
        ("CMS", text_pixels(["CMS"])),
        ("ETL", text_pixels(["ETL"])),
        ("ETROC", text_pixels(["ETR", "OC"], top=1, font=FONT_4X6, gap=2)),     # rows 0 and 15 stay off
        ("FNAL", text_pixels(["FN", "AL"], top=1, font=FONT_4X6, gap=2)),       # rows 0 and 15 stay off
        ("SMU", text_pixels(["SMU"])),
        ("cross", {(r, c) for r, c in grid if r in (7, 8) or c in (7, 8)}),
        ("X", {(r, c) for r, c in grid if r == c or r + c == n - 1}),
        ("diamond", {(r, c) for r, c in grid if abs(r - centre) + abs(c - centre) == 7}),
        ("ring", {(r, c) for r, c in grid if 4.5 <= dist(r, c) <= 5.8}),
        ("smiley", face | eyes | mouth),
    ]
    return [(name, {(n - 1 - r, n - 1 - c) for r, c in pixels}) for name, pixels in drawn]


def pattern_text(pixels):
    """16 lines of text for a pixel set ('#' = injected, '.' = off), as seen: (row 15, col 15) top-left, (0, 0) bottom-right."""
    return "\n".join("".join("#" if (r, c) in pixels else "." for c in range(15, -1, -1)) for r in range(15, -1, -1))


def run_cosmic_acquisition(rb, mapping, chips, *, duration, chunk_seconds, output_dir, info, run_number,
                           report_interval=10, lock_check_interval=60, read_interval=0.1, max_read_errors=50, read_timeout=10.0, read_budget=1.0,
                           inject_count=0, inject_mode="random", inject_prepare=None, inject_labels=None):
    """Continuous self-triggered acquisition for a cosmic run (no charge injection unless inject_count > 0).

    inject_count > 0: that many single QInj pulses are sent at random times (uniform in 0..duration, one pulse
    each, fixed charge); with inject_mode "pattern" they are evenly spaced and inject_prepare(i) is called
    before pulse i (the caller switches QInjEn to the i-th pixel pattern). The QInjEn/QSel setup is done by the caller. Scheduled and actual send times go to
    injections.csv (seconds since the start of the acquisition).

    Raw 32-bit FIFO words go to output_dir/run_<NNNN>_file_<n>_PF.dat (little-endian, same layout as the
    notebook), a new file every chunk_seconds. run_info.json records the configuration, the
    start/end time, the words per file and why the run ended; it is rewritten at every file
    change, so a crash still leaves a usable record. Ctrl+C stops cleanly and closes the files.
    """
    import signal
    import struct
    import threading
    import time
    from datetime import datetime, timezone
    from tamalero.FIFO import FIFO
    from pathfinder_control import configure_readout_links, check_links

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = list(chips)
    fifo = FIFO(rb)
    fifo.reset()
    rb.reset_data_error_count()
    configure_readout_links(rb, mapping, ids)
    rb.rerun_bitslip()
    if not all(item["all_locked"] for item in check_links(rb, mapping, ids).values()):
        raise RuntimeError("Link lock lost before the cosmic run; trigger not enabled")
    fifo.use_etroc_data()
    time.sleep(1)
    rb.enable_etroc_trigger()
    time.sleep(1)

    utc = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    files, state = [], {"total_words": 0, "read_errors": 0, "lock_lost_checks": 0, "backlog_rounds": 0}
    info = dict(info, run_number=run_number, duration_s=duration, chunk_seconds=chunk_seconds, read_interval_s=read_interval, start_utc=utc(), output_dir=str(output_dir))
    import random
    if inject_count and inject_mode == "pattern":       # evenly spaced, in the middle of each interval
        schedule = [(i + 0.5) * duration / inject_count for i in range(inject_count)]
    else:
        schedule = sorted(random.uniform(0, duration) for _ in range(inject_count)) if inject_count else []
    sent = {}                        # index -> (seconds since start, UTC time) of the injections that were sent
    if inject_count:
        state["injections_sent"] = 0
        state["injection_errors"] = 0

    def write_injections():
        if not inject_count:
            return
        rows = ["index,scheduled_s,sent_s,sent_utc,pattern"]
        for i, t in enumerate(schedule):
            s = sent.get(i)
            label = inject_labels[i] if inject_labels else ""
            rows.append(f"{i},{t:.3f},{s[0]:.3f},{s[1]},{label}" if s else f"{i},{t:.3f},,,{label}")
        (output_dir / "injections.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def write_info(status):
        write_injections()
        record = dict(info, status=status, files=files, **state)
        (output_dir / "run_info.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")

    write_info("running")
    print(f"Cosmic run started: {duration} s, new file every {chunk_seconds} s -> {output_dir}", flush=True)
    handle, file_started, errors_in_a_row, next_injection = None, 0.0, 0, 0
    start = last_report = last_lock = time.time()
    status = "completed"

    class ReadTimeout(Exception):
        pass

    def on_alarm(signum, frame):
        raise ReadTimeout()

    def read_bounded():
        """Drain the FIFO like FIFO.read(), but give up after read_budget seconds.

        FIFO.read() loops 'while occupancy > 0'. If data arrive as fast as they are read, it
        never returns: no data are written, no new file is started and the run never ends.
        Here the loop is cut off after read_budget seconds; the rest is read in the next round.
        """
        data, t0, occupancy = [], time.time(), 0
        while True:
            occupancy = fifo.get_occupancy()
            if occupancy <= 0:
                return data, False, 0
            if time.time() - t0 >= read_budget:
                return data, True, occupancy
            data += fifo.read_block(250, dispatch=True).value()

    # A FIFO call that never returns would stop the file rollover and the end of the run.
    # SIGALRM interrupts it after read_timeout seconds (Linux/macOS, main thread only).
    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    old_handler = signal.signal(signal.SIGALRM, on_alarm) if use_alarm else None
    try:
        while time.time() - start < duration:
            if handle is None:
                path = output_dir / f"run_{run_number:0{RUN_DIGITS}d}_file_{len(files)}_PF.dat"
                handle = open(path, "wb")
                file_started = time.time()
                files.append({"name": path.name, "start_utc": utc(), "words": 0})
                print(f"Opening new file: {path.name}", flush=True)
            while next_injection < len(schedule) and schedule[next_injection] <= time.time() - start:
                try:
                    if inject_prepare is not None:       # e.g. switch QInjEn to the next pattern (I2C writes, reading is paused meanwhile)
                        t_prepare = time.time()
                        inject_prepare(next_injection)
                        print(f"[INFO] Injection {next_injection}: "
                              f"{inject_labels[next_injection] if inject_labels else 'prepared'} set in {time.time() - t_prepare:.1f} s", flush=True)
                    fifo.send_Qinj_only(count=1)
                    sent[next_injection] = (time.time() - start, utc())
                    state["injections_sent"] += 1
                except Exception as exc:
                    state["injection_errors"] += 1
                    print(f"[WARNING] Injection {next_injection} failed: {exc}", flush=True)
                next_injection += 1
            try:
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, read_timeout)
                try:
                    raw, backlog, occupancy = read_bounded()
                finally:
                    if use_alarm:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                errors_in_a_row = 0
            except ReadTimeout:
                errors_in_a_row += 1
                state["read_errors"] += 1
                print(f"[WARNING] fifo.read() did not return within {read_timeout:g} s ({errors_in_a_row} in a row)", flush=True)
                if errors_in_a_row >= max_read_errors:
                    raise RuntimeError(f"{max_read_errors} FIFO read problems in a row; run stopped")
                continue
            except Exception as exc:
                errors_in_a_row += 1
                state["read_errors"] += 1
                print(f"[WARNING] FIFO read error ({errors_in_a_row} in a row): {exc}", flush=True)
                if errors_in_a_row >= max_read_errors:
                    raise RuntimeError(f"{max_read_errors} FIFO read errors in a row; run stopped")
                time.sleep(1)
                continue
            if backlog:
                state["backlog_rounds"] += 1
                if state["backlog_rounds"] == 1 or state["backlog_rounds"] % 20 == 0:
                    print(f"[WARNING] FIFO not drained after {read_budget:g} s (occupancy {occupancy}); "
                          f"data arrive faster than they are read ({state['backlog_rounds']} rounds)", flush=True)
            if raw:
                handle.write(struct.pack(f"<{len(raw)}I", *raw))
                handle.flush()
                files[-1]["words"] += len(raw)
                state["total_words"] += len(raw)
            time.sleep(read_interval)     # slows the DAQ to avoid uhal UDP errors in the FIFO read
            now = time.time()
            if now - file_started >= chunk_seconds:
                handle.close()
                handle = None
                files[-1]["end_utc"] = utc()
                write_info("running")
            if now - last_report >= report_interval:
                last_report = now
                try:
                    extra = f" fifo_full={fifo.is_full()} lost_words={fifo.get_lost_word_count()}"
                except Exception:
                    extra = ""
                print(f"[{int(now - start)} s] files={len(files)} words={state['total_words']} "
                      f"read_errors={state['read_errors']} backlog_rounds={state['backlog_rounds']}{extra}", flush=True)
            if now - last_lock >= lock_check_interval:
                last_lock = now
                try:
                    if not all(item["all_locked"] for item in check_links(rb, mapping, ids).values()):
                        state["lock_lost_checks"] += 1
                        print("[WARNING] An E-link is not locked; data may be missing (run continues)", flush=True)
                except Exception as exc:
                    print(f"[WARNING] Link lock check failed: {exc}", flush=True)
    except KeyboardInterrupt:
        status = "stopped by user (Ctrl+C)"
        print("\n[STOP] Ctrl+C: closing files", flush=True)
    except Exception as exc:
        status = f"failed: {exc}"
        raise
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        if handle is not None and not handle.closed:
            handle.close()
            files[-1]["end_utc"] = utc()
        try:
            rb.disable_etroc_trigger()      # stop the ETROCs from triggering once the run is over
        except Exception as exc:
            print(f"[WARNING] Could not disable the ETROC trigger: {exc}", flush=True)
        info["end_utc"] = utc()
        info["run_seconds"] = round(time.time() - start, 1)
        write_info(status)
    print(f"Cosmic run {status}: {state['total_words']} words in {len(files)} file(s), {info['run_seconds']} s -> {output_dir}", flush=True)
    if inject_count:
        print(f"Injections sent: {state['injections_sent']} of {inject_count} ({state['injection_errors']} failed); times in injections.csv", flush=True)
    return output_dir


def run_fc_scan(chips, identity, acquire, output_dir):
    """Scan FC clk/data delay bits 00/01/10/11. Restore exact original bits.

    Does not change pixel L1Adelay or FPGA trigger delay.
    """
    chip = chips[identity]
    regs = ("fcClkDelayEn", "fcDataDelayEn")
    def integer(v):
        return int(v.value() if hasattr(v, "value") else v)
    original = {reg: integer(chip.rd_reg(reg)) for reg in regs}
    report = {"identity": identity, "original": original, "results": {}, "status": "running"}
    try:
        for clk, data in ((0, 0), (0, 1), (1, 0), (1, 1)):
            for reg, value in zip(regs, (clk, data)):
                chip.wr_reg(reg, value)
                if integer(chip.rd_reg(reg)) != value:
                    raise RuntimeError(f"{identity}: {reg} readback mismatch")
            result = acquire()
            report["results"][f"clk={clk},data={data}"] = result
            print(f"{identity} clk={clk} data={data}: {result['per_elink']}")
        report["status"] = "complete"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        errors = []
        for reg, value in original.items():
            try:
                chip.wr_reg(reg, value)
                if integer(chip.rd_reg(reg)) != value:
                    raise RuntimeError("restore readback mismatch")
            except Exception as exc:
                errors.append(f"{reg}: {exc}")
        report["restore_errors"] = errors
        save_diagnostic(results_path("fc_delay", output_dir), "fc_delay", report)
        if errors:
            raise RuntimeError("FC settings restoration failed: " + "; ".join(errors))
    return report


def probe_i2c(rb, mapping, targets, repeats):
    import time
    for attempt in range(repeats):
        for identity in targets:
            bus = mapping["etrocs"][identity]["i2c"]
            try:
                lp = getattr(rb, "DAQ_LPGBT" if bus["lpgbt"] == "daq" else "TRIG_LPGBT")
                value = lp.I2C_read(reg=0, master=bus["channel"], slave_addr=bus["address"], nbytes=1, adr_nbytes=2)
                print(f"{attempt+1}/{repeats} {identity} {bus}: READ OK {value!r}")
            except Exception as exc:
                print(f"{attempt+1}/{repeats} {identity} {bus}: {type(exc).__name__}: {exc}")
        time.sleep(0.2)


def show_fc_settings(chips):
    """Print the current FC input delay bits of every initialized ETROC."""
    def integer(v):
        return int(v.value() if hasattr(v, "value") else v)
    print("Current FC input delay:")
    for identity, chip in chips.items():
        try:
            clk, data, align = (integer(chip.rd_reg(r)) for r in ("fcClkDelayEn", "fcDataDelayEn", "fcSelfAlignEn"))
            print(f"  {identity}: clk={clk} data={data} (selfAlign={align})")
        except Exception as exc:
            print(f"  {identity}: read failed: {type(exc).__name__}: {exc}")


def set_fc_settings(chips, names, pair):
    regs = ("fcClkDelayEn", "fcDataDelayEn")
    def integer(v):
        return int(v.value() if hasattr(v, "value") else v)
    saved = {(i,r): integer(chips[i].rd_reg(r)) for i in names for r in regs}
    try:
        for identity in names:
            for reg, value in zip(regs, pair):
                chips[identity].wr_reg(reg, value)
                if integer(chips[identity].rd_reg(reg)) != value:
                    raise RuntimeError(f"{identity}: {reg} mismatch")
            print(identity, dict(zip(regs,pair)))
    except BaseException:
        errors = []
        for (i,r), v in saved.items():
            try:
                chips[i].wr_reg(r,v)
                if integer(chips[i].rd_reg(r)) != v:
                    raise RuntimeError("restore mismatch")
            except Exception as exc:
                errors.append(f"{i}/{r}: {exc}")
        if errors:
            print("FC restore errors:", errors)
        raise


def workflow_menu(state, args, failed=False):
    # A snapshot of references to live objects; no reconstruction of KCU/chips.
    context = None
    if "interactive_acquire" in state:
        context = {"pixels": state["blnw_results"]["pixels"], "charge_fc": QINJ_LIVE.get("charge_fc", args.charge_fc),
                   "offset": QINJ_LIVE.get("offset", args.offset), "qinj_count": args.qinj_count, "l1a_delay": args.l1a_delay, "empty_slot_bcid": args.empty_slot_bcid,
                   "acquire": state["interactive_acquire"], "set_offset": state.get("apply_threshold_offset"),
                   "set_charge": state.get("apply_qinj_charge")}
    print("Use r to retry the failed step; continuing requires a successful check." if failed else "Step complete. Debug now or continue.")
    return interactive_checks(state.get("kcu"), state.get("rb"),
                              pathfinder_profile=Path(args.mapping).name == "pathfinder_mapping.yaml",
                              mapping=state.get("mapping"), chips=state.get("chips"), ids=state.get("ids"),
                              qinj_context=context, output_dir=args.scan_output, recovery=True, failed=failed, blnw_results=state.get("blnw_results"))


BLNW_KEYS = "<- / -> daughter card    m maps    h histograms    Tab switch    n pixel numbers on/off    q close"


def blnw_pages(chip_names, mapping=None):
    """Group the BL/NW chips into pages of four columns for show_blnw_plots().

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


def show_blnw_plots(blnw_results, mapping=None):
    """BL/NW viewer in the mplhep CMS style (applied only to this window). See _blnw_viewer()."""
    import matplotlib.pyplot as plt
    try:
        import mplhep as hep
    except ImportError:
        print("[WARNING] mplhep is not installed; BL/NW viewer uses the default matplotlib style.")
        return _blnw_viewer(blnw_results, mapping, None)
    # CMS ticks (12 / 6 pt) are long for 2 x 4 small panels: shorter ticks, same 2:1 ratio
    short_ticks = {f"{axis}tick.{kind}.size": size for axis in "xy" for kind, size in (("major", 5), ("minor", 2.5))}
    with plt.style.context([hep.style.CMS, short_ticks]):     # key presses redraw inside plt.show(), so still in this style
        return _blnw_viewer(blnw_results, mapping, hep)


def _blnw_viewer(blnw_results, mapping, hep):
    """BL/NW viewer: a single window, one page per daughter card.

    Each page is 2 x 4 panels: baseline on the top row, noise width on the bottom row,
    the hybrids H0..H3 as columns. Two views: 2D maps and 1D histograms (histograms only
    for --blnw all / etroc; 4 sample pixels are too few). Keys: left/right page,
    m maps, h histograms, Tab switch, n pixel numbers on/off, q close.
    Every baseline map has its own colour scale; noise width uses 0..15.
    Only the pixels in blnw_results["pixels"] (the pixels in use) are shown.
    Blocks until the window is closed. Nothing is saved.
    """
    import numpy as np
    import matplotlib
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
    if not pages:
        print("[INFO] No BL/NW results to plot.")
        return
    in_use = set(blnw_results.get("pixels") or [])
    has_hists = blnw_results.get("scan_mode") in ("all", "etroc")
    rows = (("baseline", "Baseline"), ("NW", "Noise width"))

    timestamp = blnw_results.get("started_at")
    if not timestamp:
        scan_time = "scan time unavailable"
    else:
        try:
            scan_time = "scan " + datetime.fromisoformat(str(timestamp)).isoformat(sep=" ", timespec="seconds")
        except (TypeError, ValueError):
            scan_time = "scan " + str(timestamp)

    def build_matrix(key, identity):
        matrix = np.full((16, 16), np.nan)
        for (row, col), value in blnw_results[key].get(identity, {}).items():
            if value is not None and (not in_use or (row, col) in in_use):
                matrix[row, col] = float(value)
        return matrix

    fig = plt.figure(figsize=(22, 11), constrained_layout=True)
    state = {"page": 0, "view": "maps", "numbers": True, "note": ""}
    numbers = []      # pixel-number text artists; their size follows the window width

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

    def draw_map(ax, matrix, key, label):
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
        if state["numbers"]:
            size = number_size()
            for row, col in np.argwhere(np.isfinite(matrix)):
                value = matrix[row, col]
                rgba = view.cmap(view.norm(value))
                brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                numbers.append(ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=size,
                                       color="black" if brightness > 0.5 else "white"))

    def draw_hist(ax, matrix, key, label):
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

    def draw():
        fig.clf()
        numbers.clear()
        title, columns = pages[state["page"]]
        maps = state["view"] == "maps"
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
                (draw_map if maps else draw_hist)(ax, build_matrix(key, identity), key, f"{slot_label(identity, columns)}  {name}")
        fig.suptitle(f"BL/NW  -  {page_title(title, columns)}  -  {'2D maps' if maps else 'Histograms'}  "
                     f"(page {state['page'] + 1}/{len(pages)}, {scan_time})", fontsize=13)
        fig.supxlabel(BLNW_KEYS + (f"        [{state['note']}]" if state["note"] else ""), fontsize=9, color="dimgray")
        fig.canvas.draw_idle()

    def on_key(event):
        state["note"] = ""
        if event.key in ("right", "left"):
            state["page"] = (state["page"] + (1 if event.key == "right" else -1)) % len(pages)
        elif event.key == "m":
            state["view"] = "maps"
        elif event.key in ("h", "tab"):
            if has_hists:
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

    def on_resize(event):
        size = number_size()
        for text in numbers:
            text.set_fontsize(size)

    # Matplotlib's own keys (left/right = back/forward, h = home, ...) would clash with the viewer keys.
    manager = fig.canvas.manager
    if manager is not None and getattr(manager, "key_press_handler_id", None) is not None:
        fig.canvas.mpl_disconnect(manager.key_press_handler_id)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("resize_event", on_resize)
    draw()

    backend = matplotlib.get_backend().lower()
    if backend in ("agg", "pdf", "ps", "svg", "cairo", "template") or "inline" in backend:
        print(f"[WARNING] Matplotlib backend '{backend}' cannot open a window (no display?); BL/NW plots not shown.")
        plt.close(fig)
        return
    print(f"[INFO] BL/NW viewer: {len(pages)} page(s). Keys: {BLNW_KEYS}. The script continues after the window is closed.", flush=True)
    plt.show()
    plt.close(fig)


def tamalero_colors():
    """Return (red, green, blue, yellow, cyan) from tamalero.colors, the colors used everywhere else in tamalero.

    Imported at call time because the repository path is set up in Step 0. Falls back to plain text
    if tamalero.colors cannot be imported.
    """
    try:
        from tamalero.colors import red, green, blue, yellow, cyan
        return red, green, blue, yellow, cyan
    except Exception:
        plain = lambda text: text
        return plain, plain, plain, plain, plain


def status_line(message, level="info"):
    """Format '[LEVEL] message' with tamalero colors: success green, warning yellow, error red, info blue."""
    red, green, blue, yellow, cyan = tamalero_colors()
    paint = {"success": green, "warning": yellow, "error": red, "info": blue}.get(level, lambda text: text)
    return paint(f"[{level.upper()}] {message}")


def set_line_wrap(enabled):
    """Turn terminal auto-wrap on/off (ANSI DECAWM). Long lines are cut at the window edge, not wrapped."""
    if sys.stdout.isatty() and (os.name != "nt" or os.environ.get("WT_SESSION")):
        sys.stdout.write("\033[?7h" if enabled else "\033[?7l")
        sys.stdout.flush()


def main(args):
    if not args.wrap:
        set_line_wrap(False)
        atexit.register(set_line_wrap, True)
    show_run_plan(args)
    if args.step:
        args.interactive = True
    if args.monitor_seconds < 1 or args.qinj_count < 1 or args.fifo_reads < 1:
        raise ValueError("monitor-seconds and qinj-count must be positive")

    if not 0 <= args.empty_slot_bcid <= 4095:
        raise ValueError("empty-slot-bcid must be in 0..4095")
    if not 0 <= args.trigger_delay <= 511 or not 0 <= args.l1a_delay <= 511:
        raise ValueError("trigger-delay and l1a-delay must be in 0..511")
    if not 1 <= args.charge_fc <= 32:
        raise ValueError("charge-fc must be in 1..32")
    if args.duration < 1 or args.chunk_seconds < 1:
        raise ValueError("duration and chunk-seconds must be positive")
    if args.read_interval < 0:
        raise ValueError("read-interval must not be negative")
    if args.inject_count < 0:
        raise ValueError("inject-count must not be negative")
    if args.inject_count and args.stage != "cosmics":
        raise ValueError("--inject-count is only used with --stage cosmics (the qinj stage has --qinj-count)")
    if args.inject_mode == "pattern" and not args.inject_count:
        raise ValueError("--inject-mode pattern needs --inject-count N")
    # Paths on the command line are relative to where the script was started (Step 0 changes the directory).
    import pathlib      # main() imports Path again in Step 0, so the name Path is not usable before that
    for name in ("blnw_db", "setup"):
        if getattr(args, name) is not None:
            setattr(args, name, pathlib.Path(getattr(args, name)).expanduser().resolve())
    if args.setup is not None and not args.setup.is_file():
        raise FileNotFoundError(f"--setup file not found: {args.setup}")
    args.blnw_load_kind = None
    if args.blnw_load:
        ref = args.blnw_load.strip()
        if ref == "latest":
            args.blnw_load_kind = "latest"
        elif ref.isdigit() or re.fullmatch(r"\d{8}T\d{6}Z", ref):
            args.blnw_load_kind = "scan"
        elif ref.endswith(".pkl"):
            pkl = pathlib.Path(ref).expanduser().resolve()
            if not pkl.is_file():
                raise FileNotFoundError(f"--blnw-load pickle not found: {pkl}")
            args.blnw_load, args.blnw_load_kind = str(pkl), "pkl"
        else:
            raise ValueError("--blnw-load must be latest, a scan number (42), a scan tag (20261213T153000Z) or a .pkl path")
    if args.blnw_match == "name" and args.setup is None:
        raise ValueError("--blnw-match name needs --setup (the hybrid names come from the setup file)")

    # Notebook code cell 2
    announce('0. Repository setup', 'Set repository paths and locate drivers.', 'Repository and driver paths must match this test installation.')
    import os
    import sys
    from pathlib import Path

    # Replace this with the repository root on the computer running this kernel.
    # The root contains configs/, address_table/, tamalero/, and pathfinder/.
    TAMALERO_ROOT = args.repo_root.expanduser().resolve()
    global RESULTS_ROOT
    RESULTS_ROOT = TAMALERO_ROOT / "pathfinder" / "results"
    L1A_TABLE.clear()
    if args.l1a_table:
        table_path, table_trig_dly, table = load_l1a_table(args.l1a_table, RESULTS_ROOT / "l1a_delay")
        L1A_TABLE.update(table)
        print(f"L1Adelay table: {table_path}: " + ", ".join(f"{i}={v}" for i, v in table.items()))
        if table_trig_dly is not None and table_trig_dly != args.trigger_delay:
            print(f"[WARNING] The table was built at TRIG_DLY_SEL={table_trig_dly}, but --trigger-delay is {args.trigger_delay}; rescan if they differ.")

    if not (TAMALERO_ROOT / "tamalero" / "ETROC.py").is_file():
        raise FileNotFoundError(f"Incorrect repository root: {TAMALERO_ROOT}")

    if not (TAMALERO_ROOT / "pathfinder" / "pathfinder_control.py").is_file():
        raise FileNotFoundError(f"Missing pathfinder_control.py in {TAMALERO_ROOT / 'pathfinder'}")

    # Restart the kernel before using this cell to switch driver repositories.
    sys.path.insert(0, str(TAMALERO_ROOT))
    sys.path.insert(0, str(TAMALERO_ROOT / "pathfinder"))
    os.environ["TAMALERO_BASE"] = str(TAMALERO_ROOT)
    # Legacy drivers resolve configs/ relative to the repository root.
    os.chdir(TAMALERO_ROOT)

    print("Python:", sys.executable)
    print("Repository:", TAMALERO_ROOT)
    print("Working directory:", Path.cwd())

    # Notebook code cell 4
    announce('1. Test parameters', 'Load control functions and apply command-line selections.', 'Review mapping, chip selection and connection parameters.')
    from html import escape
    from IPython.display import HTML, display
    from tqdm.auto import tqdm


    def show_status(message, level="info"):
        print(status_line(message, level))


    from pathlib import Path
    import os
    import inspect

    from pathfinder_control import (
        read_clock_configuration,
        load_mapping, expand_selection, build_elinks, build_readout_masks,
        initialize_etrocs, InitializationError,
        check_connections, check_links, configure_readout_links, build_trigger_mask, initialize_pathfinder_links,
    )

    MAPPING_PATH = Path(args.mapping) if Path(args.mapping).is_absolute() else TAMALERO_ROOT / "pathfinder" / args.mapping
    ENABLE_SELECTION = args.selection
    # ENABLE_SELECTION = {m: "all" for m in range(1, 8)}
    # For Eliminator, replace both settings above with:
    # MAPPING_PATH = TAMALERO_ROOT / "pathfinder" / "eliminator_mapping.yaml"
    # ENABLE_SELECTION = {1: [1], 3: [1], 4: [1]}
    # ENABLE_SELECTION = {m: "all" for m in range(1, 5)}

    KCU_IP = args.ip
    READOUTBOARD_ID = args.rb_id
    READOUTBOARD_CONFIG = args.board_config
    ELINK_WIDTH = {320: 2, 640: 3}[args.rate]
    TAMALERO_BASE = os.environ.get("TAMALERO_BASE")

    basic_checks_passed = False

    # Notebook code cell 6
    announce('2. Wiring preview', 'Resolve selected ETROCs using the mapping YAML.', 'I2C routes and readout masks should match the connected hardware.')
    mapping = load_mapping(MAPPING_PATH)
    ids = expand_selection(mapping, ENABLE_SELECTION)
    USE_TRIG = "trig" in mapping["lpgbts"]
    basic_checks_passed = False

    print(f"Selected {len(ids)} ETROCs: {ids}")
    for identity in ids:
        cfg = mapping["etrocs"][identity]
        bus = cfg["i2c"]
        print(f"{identity}: I2C={bus['lpgbt']}/M{bus['channel']}/"
              f"0x{bus['address']:02X}, elinks={build_elinks(mapping, identity)}")

    # Setup file: board / hybrid names and HV per slot, temperature and note (stored with every BL/NW scan).
    SETUP, SETUP_SLOTS = None, {}
    if args.setup is not None:
        from blnw_db import load_setup
        SETUP = load_setup(args.setup, mapping)
        SETUP_SLOTS = SETUP["slots"]
        print(f"Setup file: {SETUP['path']}"
              + (f"; temperature {SETUP['temperature_c']} C" if SETUP["temperature_c"] is not None else "")
              + (f"; note: {SETUP['note']}" if SETUP["note"] else ""))
        for identity in ids:
            slot = SETUP_SLOTS.get(identity, {})
            print(f"  {identity}: board={slot.get('board') or '-'}, hybrid={slot.get('hybrid') or '-'}, "
                  f"HV={slot['hv_v'] if slot.get('hv_v') is not None else '-'} V")
        unnamed = [i for i in ids if not SETUP_SLOTS.get(i, {}).get("hybrid")]
        if unnamed:
            show_status(f"No hybrid name in the setup file for {unnamed}: their BL/NW history is matched by slot", "warning")
    BLNW_MATCH = args.blnw_match or ("name" if SETUP is not None else "slot")
    RUN_NOTE = "; ".join(text for text in ((SETUP or {}).get("note"), args.note) if text)
    # Written into the QInj and cosmics records, next to the BL/NW sources.
    RUN_RECORD = {"note": RUN_NOTE, "setup_file": (SETUP or {}).get("path"),
                  "temperature_c": (SETUP or {}).get("temperature_c"),
                  "setup": {i: SETUP_SLOTS[i] for i in ids if i in SETUP_SLOTS}}

    if args.scan_selection and not set(expand_selection(mapping, args.scan_selection)).issubset(ids):
        raise ValueError("scan-selection must be a subset of --selection")
    if not isinstance(args.phase_settings, dict) or any(
        i not in ids or type(p) is not int or not 0 <= p <= 14 for i, p in args.phase_settings.items()
    ):
        raise ValueError("phase-settings must map selected IDs to integer phases 0..14")
    preview_masks = build_readout_masks(mapping, ids)
    for bank, mask in preview_masks.items():
        print(f"Bank {bank} disable mask: 0x{mask:07X}")

    # Notebook code cell 8
    announce('2.1. Trigger preview', 'Calculate the trigger mask without writing hardware.', 'Trigger sources must be included in the readout selection.')
    # Select trigger sources independently from readout selection.
    TRIGGER_SELECTION = args.trigger_selection if args.trigger_selection is not None else args.selection
    TRIGGER_COMBINATION_LOGIC = 1 if args.trigger_logic == "and" else 0

    trigger_ids = expand_selection(mapping, TRIGGER_SELECTION)

    if not set(trigger_ids).issubset(set(ids)):
        extra = [i for i in trigger_ids if i not in ids]
        raise ValueError(f"--trigger-selection must be a subset of --selection; not in --selection: {extra}")

    preview_trigger_mask = build_trigger_mask(mapping, trigger_ids)

    print("Trigger ETROCs:", trigger_ids)
    print(f"Trigger mask: 0x{preview_trigger_mask:07X}")

    if args.stage == "preview":
        if args.interactive:
            print("[INFO] Interactive hardware diagnostics are skipped in offline preview mode.")
        print('Offline preview complete. Next: --stage motherboard to configure and check the motherboard.', flush=True)
        return

    # Notebook code cell 10
    while True:
        try:
            announce('3. KCU connection', 'Connect to KCU and perform the register loopback test.', 'Loopback must pass. Initial optical status is not the final post-configuration result.')
            from tamalero.KCU import KCU
            from tamalero.ReadoutBoard import ReadoutBoard
            from tamalero.ETROC import ETROC

            if "i2c_master" not in inspect.signature(ETROC.__init__).parameters:
                raise RuntimeError("The imported ETROC driver does not support i2c_master")
            if not TAMALERO_BASE:
                raise RuntimeError("Set TAMALERO_BASE to the existing Tamalero project root")

            xml_path = Path(TAMALERO_BASE) / "address_table" / "generic" / "etl_test_fw.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(xml_path)

            print(f"ETROC driver: {inspect.getfile(ETROC)}")
            print(f"Address table: {xml_path}")
            kcu = KCU(
                name="kcu",
                ipb_path=f"chtcp-2.0://localhost:10203?target={KCU_IP}:50001",
                adr_table=str(xml_path),
            )
            kcu.status()
            loopback_value = 0xABCD1234
            kcu.write_node("LOOPBACK.LOOPBACK", loopback_value)
            received = kcu.read_node("LOOPBACK.LOOPBACK").value()
            if received != loopback_value:
                raise RuntimeError(f"Loopback failed: wrote 0x{loopback_value:X}, read 0x{received:X}")
            show_status("KCU loopback passed", "success")

            # Notebook code cell 12
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('4. Motherboard initialization', 'Create rb, configure declared lpGBTs, configure TRIG clocks and enable the selected data links.', 'Both declared lpGBT objects must be available; ELINK_WIDTH must read back correctly.')
            USE_TRIG = "trig" in mapping["lpgbts"]
            if USE_TRIG:
                upstream = mapping["lpgbts"]["trig"]["control"]
                if (upstream["via"], upstream["channel"], upstream["address"]) != ("daq", 0, 0x72):
                    raise RuntimeError("The YAML TRIG route differs from the current DAQ M0 / 0x72 driver route")

            basic_checks_passed = False
            chips = {}
            initialized_ids = ()
            etroc_register_checks_done = False
            etroc_power_checks_done = False
            blnw_scan_passed = False
            rb = ReadoutBoard(
                rb=READOUTBOARD_ID, kcu=kcu, config=READOUTBOARD_CONFIG,
                trigger=USE_TRIG, verbose=True, skip_vtrx=args.skip_vtrx,
            )
            if USE_TRIG and (not rb.trigger or getattr(rb, "TRIG_LPGBT", None) is None):
                raise RuntimeError("TRIG lpGBT was not initialized")

            # Retain the TRIG clock configuration verified during hardware testing.
            if USE_TRIG:
                rb.TRIG_LPGBT.configure_clocks(0x0fffffff)
                show_status("TRIG ECLK0-27 configured; verify readback below", "info")

            width_node = f"READOUT_BOARD_{rb.rb}.ELINK_WIDTH"
            rb.kcu.write_node(width_node, ELINK_WIDTH)
            width = rb.kcu.read_node(width_node).value()
            if width != ELINK_WIDTH:
                raise RuntimeError(f"ELINK_WIDTH mismatch: expected {ELINK_WIDTH}, received {width}")
            # Enable the selected data links here; every other link stays masked.
            applied_masks = configure_readout_links(rb, mapping, ids)
            print(f"Initialized controllers: {list(mapping['lpgbts'])}; selected data links enabled: {ids}")

            # Notebook code cell 14
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('4.1. Optical-link configuration and checks', 'Configure optical links, verify readback and monitor uplinks, then check lpGBT status.', 'For Pathfinder, both READY flags must stay 1 and FEC counters stay 0 at the sampled times.')
            optical_checks_passed = False
            optical_init_result = None

            if Path(MAPPING_PATH).name == "pathfinder_mapping.yaml":
                optical_init_result = initialize_pathfinder_links(
                    rb,
                    monitor_seconds=args.monitor_seconds,
                )
                optical_checks_passed = True
            else:
                show_status(
                    "Skipping Pathfinder optical initialization for this mapping",
                    "info",
                )

            print("Checking DAQ/TRIG LpGBT base configuration:")
            daq_link_good = rb.DAQ_LPGBT.link_status()
            show_status(f"DAQ LpGBT Link Good: {daq_link_good}", "success" if daq_link_good else "error")
            if USE_TRIG:
                trig_link_good = rb.TRIG_LPGBT.link_status()
                show_status(f"TRIG LpGBT Link Good: {trig_link_good}", "success" if trig_link_good else "error")
            fec_errors_before_reset = rb.get_FEC_error_count()
            # print(f"FEC Errors: DAQ LpGBT = {fec_errors_before_reset.get('DAQ', 'N/A')}")

            if not daq_link_good:
                basic_checks_passed = False
                raise RuntimeError("DAQ lpGBT link is not good; stop before ETROC initialization")


        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    if args.stage == 'motherboard':
        print('Motherboard stage complete. With no daughter boards, stop here. Review whether the Pathfinder optical profile ran or was skipped.', flush=True)
        if args.interactive:
            interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == 'pathfinder_mapping.yaml', mapping=mapping, chips=chips, ids=ids, blnw_results=locals().get("blnw_results"))
        return
    while True:
        try:
            announce('5. ETROC initialization', 'Create the selected ETROC objects.', 'Selected chips must be connected; motherboard-only runs stop before this step.')
            basic_checks_passed = False
            chips = dict(chips)
            initialized_ids = ()
            etroc_register_checks_done = False
            etroc_power_checks_done = False
            blnw_scan_passed = False
            existing = dict(chips)
            routes = {(mapping["etrocs"][i]["i2c"]["lpgbt"], mapping["etrocs"][i]["i2c"]["channel"],
                       mapping["etrocs"][i]["i2c"]["address"]): chip for i, chip in existing.items()}
            def reuse_etroc(*pos, **kw):
                bank = "daq" if kw.get("i2c_master") is rb.DAQ_LPGBT else "trig"
                key = (bank, kw.get("i2c_channel"), kw.get("i2c_adr"))
                return routes[key] if key in routes else ETROC(*pos, **kw)
            try:
                chips = initialize_etrocs(rb, mapping, ids, etroc_factory=reuse_etroc, strict=False, verbose=False)
            except InitializationError as exc:
                chips.update(exc.initialized_chips)
                print(f"Failed ETROC: {exc.failed_id}; completed: {list(chips)}")
                raise
            initialized_ids = tuple(ids)
            show_status(f"Initialized {len(chips)} ETROCs: {list(chips)}", "success")
            if args.softboot_retries > 0:
                from pathfinder_control import softboot_unready_etrocs
                softboot_report = softboot_unready_etrocs(chips, retries=args.softboot_retries)
                if softboot_report:
                    show_status(f"softBoot applied to {list(softboot_report)}", "warning")

            # Notebook code cell 22
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    if args.stage == 'etroc-init':
        print('ETROC initialization stage complete. ETROC communication/register checks (Step 5.1) and power mode have not run.', flush=True)
        if args.interactive:
            interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == 'pathfinder_mapping.yaml', mapping=mapping, chips=chips, ids=ids, blnw_results=locals().get("blnw_results"))
        return
    while True:
        try:
            announce('5.1. ETROC communication and register checks', 'Check I2C communication with the initialized chips, then read the key registers.', 'A failed I2C check names the ETROC and the error; register readings are printed per chip.')
            basic_checks_passed = False
            etroc_register_checks_done = False
            etroc_power_checks_done = False
            blnw_scan_passed = False
            if not ids or tuple(ids) != initialized_ids or list(chips) != ids:
                raise RuntimeError("Selection is empty or initialization is incomplete; rerun initialization")
            connection_results = check_connections(chips)
            for identity, result in connection_results.items():
                show_status(f"{identity}: connected={result['connected']}, error={result['error']}", "success" if result["connected"] else "error")
            failed_i2c = {identity: result["error"] for identity, result in connection_results.items() if not result["connected"]}
            if failed_i2c:
                raise RuntimeError("I2C check failed for " + "; ".join(f"{identity}: {error}" for identity, error in failed_i2c.items()))

            etroc_register_results = {}
            for identity, etroc in chips.items():
                values = {}
                etroc_register_results[identity] = values
                try:
                    etroc.wr_reg("PS_CapRst", 1)
                    etroc.wr_reg("PS_CapRst", 0)
                    for register in ("disScrambler", "controllerState", "pllUnlockCount", "L1Adelay"):
                        values[register] = etroc.rd_reg(register)
                    print(f"{identity}: {values}")
                    if values["disScrambler"] != 1:
                        show_status(f"{identity}: disScrambler differs from the legacy expected value 1", "warning")
                    if values["controllerState"] != 11:
                        show_status(f"{identity}: controllerState differs from the legacy expected value 11", "warning")
                except Exception as exc:
                    values["error"] = str(exc)
                    raise RuntimeError(f"ETROC register check failed for {identity}: {exc}") from exc
            etroc_register_checks_done = True

            # Notebook code cells 24 and 26
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('5.2. High power mode', 'Apply ETROC high power mode and verify it (skipped with --skip-high-power).', 'Power-mode readback must report high at the sampled pixel.')
            basic_checks_passed = False
            etroc_power_checks_done = False
            blnw_scan_passed = False
            if tuple(ids) != initialized_ids or list(chips) != ids:
                raise RuntimeError("Selection changed or initialization is incomplete")
            if not etroc_register_checks_done:
                raise RuntimeError("Complete the ETROC register configuration cell first")
            etroc_power_results = {}
            if args.skip_high_power:
                show_status("High power mode skipped (--skip-high-power); ETROCs keep their current power mode", "warning")
            else:
                for identity, etroc in chips.items():
                    try:
                        etroc.set_power_mode(mode="high", row=0, col=0, broadcast=True)
                    except Exception as exc:
                        raise RuntimeError(f"High power configuration failed for {identity}") from exc

                for identity, etroc in chips.items():
                    try:
                        mode = etroc.get_power_mode(row=8, col=8)
                        etroc_power_results[identity] = mode
                        print(f"{identity}: power mode at pixel (8, 8) = {mode}")
                        if mode != "high":
                            raise RuntimeError(f"Expected high power mode, received {mode!r}")
                    except Exception as exc:
                        raise RuntimeError(f"Power mode verification failed for {identity}") from exc
                show_status("High power mode configured; sampled pixel readbacks passed", "success")
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    if args.stage == 'etroc-power':
        print('ETROC power stage complete' + (' (high power mode skipped).' if args.skip_high_power else '.') + ' Link rate and merge configuration (Step 5.3) has not run.', flush=True)
        if args.interactive:
            interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == 'pathfinder_mapping.yaml', mapping=mapping, chips=chips, ids=ids, blnw_results=locals().get("blnw_results"))
        return
    while True:
        try:
            announce('5.3. Link rate and merge configuration', 'Apply merged trigger data (ETROC and FPGA trigger bits) and the link rate.', 'Merge, TRIG_DATA_SIZE and rate readbacks must pass; subsequent link retries preserve these settings.')
            basic_checks_passed = False
            etroc_power_checks_done = False
            blnw_scan_passed = False
            if tuple(ids) != initialized_ids or list(chips) != ids:
                raise RuntimeError("Selection changed or initialization is incomplete")
            if not etroc_register_checks_done:
                raise RuntimeError("Complete the ETROC register configuration cell first")

            import time

            # Configure merged data and keep ETROC/FPGA trigger widths consistent.
            TRIGGER_BITS = args.trigger_bits  # Current test: 0, 1, or 2 bits

            def as_int(value):
                return int(value.value() if hasattr(value, "value") else value)

            if TRIGGER_BITS not in (0, 1, 2):
                raise ValueError("This test supports TRIGGER_BITS = 0, 1, or 2")

            if not ids or any(identity not in chips for identity in ids):
                raise RuntimeError("Initialize all selected ETROCs first")

            for identity in ids:
                chip = chips[identity]
                chip.set_mergeTriggerData("merge")
                chip.set_triggerGranularity(TRIGGER_BITS)

                merge = as_int(chip.rd_reg("mergeTriggerData"))
                bits = as_int(chip.get_triggerGranularity())
                if merge != 1 or bits != TRIGGER_BITS:
                    raise RuntimeError(
                        f"{identity}: merge={merge}, trigger_bits={bits}"
                    )
                print(f"{identity}: merge={merge}, trigger_bits={bits}")

            node = f"READOUT_BOARD_{rb.rb}.TRIG_DATA_SIZE"
            rb.kcu.write_node(node, TRIGGER_BITS)
            actual = as_int(rb.kcu.read_node(node))
            if actual != TRIGGER_BITS:
                raise RuntimeError(f"FPGA TRIG_DATA_SIZE readback={actual}")

            print(f"FPGA: TRIG_DATA_SIZE={actual}")
            from pathfinder_control import set_link_rate, apply_etroc_phases, check_link_rate
            set_link_rate(rb, chips, mbps=args.rate)
            applied_masks = configure_readout_links(rb, mapping, ids)
            if args.phase_settings:
                set_fixed_phase_groups(rb, mapping, list(args.phase_settings))
                apply_etroc_phases(rb, mapping, chips, args.phase_settings)
            rb.rerun_bitslip()
            time.sleep(1.0)
            # Read everything back once more and show the current values.
            rate_report = check_link_rate(rb, chips, mbps=args.rate, verbose=False)
            if not rate_report["consistent"]:
                raise RuntimeError("Link rate check failed: " + "; ".join(rate_report["mismatches"]))
            def layer_rate(prefix):
                values = {info["mbps"] for key, info in rate_report["layers"].items()
                          if key.startswith(prefix) and "mbps" in info and not info.get("unused")}
                return "/".join(str(v) for v in sorted(values))
            print(f"Rate read back (Mbps): FPGA={layer_rate('FPGA')}, DAQ lpGBT={layer_rate('DAQ')}, "
                  f"TRIG lpGBT={layer_rate('TRIG') or 'n/a'}, ETROC={'/'.join(sorted({layer_rate(i) for i in chips}))}")
            print("Readout masks read back: " + ", ".join(
                f"{'DAQ' if bank == 0 else 'TRIG'}=0x{mask:07X}" for bank, mask in sorted(applied_masks.items())))
            show_status(f"Link rate {args.rate} Mbps; merge on; trigger bits {TRIGGER_BITS} (ETROC and FPGA)", "success")
            etroc_power_checks_done = True
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce("6. E-link lock check", "Check selected E-link locks before pixel calibration.", "On failure use compare, masks, phase scan/apply, then retry this check.")
            if args.stage != "eprx-phase-scan":
                configure_readout_links(rb, mapping, ids)
                rb.rerun_bitslip()
                current_links = check_links(rb, mapping, ids)
                for identity, result in current_links.items():
                    for link in result["links"]:
                        print(f"{identity}: {link['lpgbt'].upper()} E-link {link['elink']}, "
                              f"locked={link['locked']}, error={link['error']}")
                locked_count = sum(bool(link["locked"]) for result in current_links.values() for link in result["links"])
                link_count = sum(len(result["links"]) for result in current_links.values())
                print(f"E-link lock: {locked_count}/{link_count}")
                unlocked_ids = [i for i, item in current_links.items() if not item["all_locked"]]
                if unlocked_ids and args.lock_retries > 0:
                    from pathfinder_control import recover_unlocked_links
                    print(f"Trying to recover {len(unlocked_ids)} unlocked ETROC(s): {unlocked_ids}")
                    recovered_links, _ = recover_unlocked_links(rb, mapping, chips, unlocked_ids, retries=args.lock_retries)
                    current_links.update(recovered_links)
                    for identity in unlocked_ids:
                        for link in current_links[identity]["links"]:
                            print(f"{identity}: {link['lpgbt'].upper()} E-link {link['elink']}, "
                                  f"locked={link['locked']}, error={link['error']}")
                    locked_count = sum(bool(link["locked"]) for result in current_links.values() for link in result["links"])
                    print(f"E-link lock after recovery: {locked_count}/{link_count}")
                    unlocked_ids = [i for i, item in current_links.items() if not item["all_locked"]]
                if unlocked_ids and not args.no_lock_scan:
                    print(f"Automatic EPRX phase scan for still-unlocked ETROC(s): {unlocked_ids}")
                    phase_summary = auto_phase_recover(rb, mapping, chips, unlocked_ids, apply=args.apply_phase,
                                                       output_dir=results_path("phase_scan", args.scan_output))
                    if any(v["applied"] for v in phase_summary.values()):
                        current_links = check_links(rb, mapping, ids)
                        for identity, result in current_links.items():
                            for link in result["links"]:
                                if identity in phase_summary or not link["locked"]:
                                    print(f"{identity}: {link['lpgbt'].upper()} E-link {link['elink']}, "
                                          f"locked={link['locked']}, error={link['error']}")
                        locked_count = sum(bool(link["locked"]) for result in current_links.values() for link in result["links"])
                        print(f"E-link lock after phase apply: {locked_count}/{link_count}")
                        unlocked_ids = [i for i, item in current_links.items() if not item["all_locked"]]
                if unlocked_ids and args.drop_unlocked:
                    dropped_unlocked = dict(locals().get("dropped_unlocked", {}))
                    for identity in unlocked_ids:
                        dropped_unlocked[identity] = [l["elink"] for l in current_links[identity]["links"] if not l["locked"]]
                    ids, trigger_ids = drop_from_run(args, mapping, rb, ids, chips, trigger_ids, unlocked_ids)
                    initialized_ids = tuple(ids)
                    show_status(f"Dropped from this run (E-link not locked): {dropped_unlocked}. Continuing with {ids}", "warning")
                elif unlocked_ids:
                    raise RuntimeError("E-link check failed before calibration")
                basic_checks_passed = True
            if args.stage in ("links", "eprx-phase-scan"):
                announce("6.1. Link diagnostics", "Read settings, masks, controllerState and lock status.",
                         "Check optical link, rate/merge, ENABLE/INVERT/TERM and masks before scanning phase.")
                if args.stage == "eprx-phase-scan":
                    from pathfinder_control import scan_etroc_phases
                    scan_ids = expand_selection(mapping, args.scan_selection or args.selection)
                    saved_groups = set_fixed_phase_groups(rb, mapping, scan_ids)
                    try:
                        scan_etroc_phases(rb, mapping, chips, args.scan_selection or args.selection,
                                         output_dir=args.scan_output)
                    finally:
                        restore_phase_groups(saved_groups)
                    print("Scan restored original phases. Select a candidate explicitly with --phase-settings.")
                print("Diagnostic stage ended; selected receivers remain enabled for inspection.")
                if args.interactive:
                    interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == "pathfinder_mapping.yaml",
                                       mapping=mapping, chips=chips, ids=ids, blnw_results=locals().get("blnw_results"))
                return


            # Notebook code cell 28
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('7. BL/NW scan settings', 'Apply pixel coverage and BL/NW save options.', 'sample scans 4 pixels per chip; all scans 256 pixels per chip; etroc scans the 64 pixels of the ETROC pattern.')
            # Choose "sample" for 4 pixels or "all" for the full 16 x 16 matrix.
            # Change it on the command line with --blnw sample|all (default: sample).
            # The scanned pixels are also the ones given thresholds and QInj later.
            BLNW_SCAN_MODE = "all" if args.stage == "cosmics" else args.pixels
            if args.stage == "cosmics" and args.pixels != "all":
                print("[INFO] cosmics stage: BL/NW coverage forced to all (256 pixels per chip)")
            BLNW_SAVE_RESULTS = not args.no_save
            BLNW_DB_PATH = args.blnw_db or TAMALERO_ROOT / "pathfinder" / "results" / "blnw" / "baseline_history.sqlite"
            BLNW_OUTPUT_DIR = BLNW_DB_PATH.parent      # the pickle backup goes next to the database

            def show_blnw_mode():
                print(f"Current BL/NW mode: {BLNW_SCAN_MODE}")
                print(f"BL/NW history database: {BLNW_DB_PATH}")
                if args.blnw_load_kind == "pkl":
                    print(f"Load saved results: {args.blnw_load} (pickle; scan skipped; saved mode must cover --blnw {BLNW_SCAN_MODE})")
                elif args.blnw_load_kind:
                    what = "newest completed result per chip" if args.blnw_load_kind == "latest" else f"scan {args.blnw_load}"
                    print(f"Load from the database: {what}; match by {BLNW_MATCH}; chips without data: {args.blnw_missing}")
                    if BLNW_MATCH == "slot" and not args.setup:
                        show_status("No --setup: BL/NW history is matched by slot (D0H1 ...); "
                                    "after moving hybrids this can load another chip's baselines", "warning")
                else:
                    print("No --blnw-load: every selected chip is scanned")
                print(f"Save new scans: {BLNW_SAVE_RESULTS} (database, and a pickle backup in {BLNW_OUTPUT_DIR})")

            show_blnw_mode()

            # Notebook code cell 30
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('7.1. BL/NW scan', 'Load saved BL/NW per chip (--blnw-load) or scan; new scans are written to the BL/NW database.', 'Check the source table and the progress bar; chips without saved data are scanned.')
            import pickle
            import io
            from contextlib import redirect_stdout
            from datetime import datetime

            def build_blnw_pixels(mode):
                if mode == "sample":
                    return [(row, col) for row in (0, 15) for col in (0, 15)]
                if mode == "all":
                    return [(row, col) for row in range(16) for col in range(16)]
                if mode == "etroc":
                    # Only the pixels of the ETROC word; the others get no baseline and stay off.
                    return sorted(next(pix for name, pix in make_inject_patterns() if name == "ETROC"))
                raise ValueError("BLNW_SCAN_MODE must be 'sample', 'all' or 'etroc'")


            blnw_scan_passed = False
            scan_pixels = build_blnw_pixels(BLNW_SCAN_MODE)
            if not ids or tuple(ids) != initialized_ids or list(chips) != ids:
                raise RuntimeError("Selection is empty or initialization is incomplete")
            if not etroc_register_checks_done or not etroc_power_checks_done:
                raise RuntimeError("Complete ETROC register and power configuration first")
            from blnw_db import BlnwHistory, age_text, git_info, slot_ranges, utc_text

            # Per chip: load a saved result (database or pickle) or scan it now.
            loaded = {}          # slot -> {(row, col): (baseline, NW)}
            blnw_sources = {}    # slot -> where its BL/NW comes from (stored with the QInj / cosmics results)
            to_scan = list(ids)
            newest_loaded = None
            history = None
            try:
                if args.blnw_load_kind == "pkl":
                    def blnw_load_error(data):
                        if not isinstance(data, dict) or "baseline" not in data or "pixels" not in data:
                            return "not a BL/NW result file"
                        if not data.get("completed"):
                            return "scan was not completed"
                        if any(p not in data["pixels"] for p in scan_pixels):
                            return f"saved mode '{data.get('scan_mode')}' does not cover requested '{BLNW_SCAN_MODE}'"
                        missing = [i for i in ids if i not in data.get("chip_name", [])]
                        if missing:
                            return f"no data for {missing}"
                        for i in ids:
                            if any((p not in data["baseline"].get(i, {})) for p in scan_pixels):
                                return f"{i}: baseline missing for some pixels"
                        return None

                    loaded_path = Path(args.blnw_load)
                    with open(loaded_path, "rb") as handle:
                        data = pickle.load(handle)
                    error = blnw_load_error(data)
                    if error is not None:
                        raise RuntimeError(f"Cannot use {loaded_path.name}: {error}")
                    for i in ids:
                        loaded[i] = {p: (data["baseline"][i].get(p), data["NW"][i].get(p)) for p in scan_pixels}
                        blnw_sources[i] = {"pickle": str(loaded_path.resolve())}
                    newest_loaded = data.get("started_at")
                    to_scan = []
                    show_status(f"Loaded BL/NW results: {loaded_path.resolve()}", "success")
                elif args.blnw_load_kind:
                    history = BlnwHistory(BLNW_DB_PATH)
                    scan_ref = None if args.blnw_load_kind == "latest" else args.blnw_load
                    selected = {i: SETUP_SLOTS.get(i, {}).get("hybrid") for i in ids}
                    found = history.find(selected, scan_pixels, match=BLNW_MATCH, scan_ref=scan_ref)
                    if args.blnw_missing == "slot":
                        # hybrids matched by name but not found: try the latest result of their slot
                        retry = {i: None for i in ids if "missing" in found[i] and BLNW_MATCH == "name" and selected[i] is not None}
                        if retry:
                            for i, again in history.find(retry, scan_pixels, match="slot", scan_ref=scan_ref).items():
                                if "missing" not in again:
                                    again["fallback"] = True
                                    found[i] = again
                    missing = [i for i in ids if "missing" in found[i]]
                    # Chips found by name in the same slot are summarized per scan; only the others get a row.
                    plain = {}       # scan_id -> slots
                    rows = []        # (slot, hybrid, source, age, note)
                    for i in ids:
                        f = found[i]
                        name = selected[i] or "-"
                        if "missing" in f:
                            action = {"scan": "-> new scan", "stop": "-> run stops"}.get(args.blnw_missing, "-> new scan")
                            rows.append((i, name, action, "", f["missing"]))
                            continue
                        notes = []
                        if f["source_slot"] != i:
                            notes.append(f"moved (was in {f['source_slot']})")
                        if f.get("fallback"):
                            notes.append("slot fallback: may be another chip")
                        elif f["matched_by"] == "slot" and BLNW_MATCH == "name":
                            notes.append("no hybrid name: matched by slot")
                        if notes:
                            source = f"scan {f['scan_id']} ({f['tag']})" + (f" {f['source_slot']}" if f["source_slot"] != i else "")
                            rows.append((i, name, source, age_text(f["started_utc"]), "; ".join(notes)))
                        else:
                            plain.setdefault(f["scan_id"], []).append(i)
                        loaded[i] = f["values"]
                        blnw_sources[i] = {k: f.get(k) for k in ("scan_id", "tag", "started_utc", "source_slot", "hybrid", "matched_by")}
                        if f.get("fallback"):
                            blnw_sources[i]["matched_by"] = "slot fallback"
                        newest_loaded = max(newest_loaded or f["started_utc"], f["started_utc"])
                    if plain:
                        print(f"\n{'Source':<38}{'Age':<10}Chips")
                        for scan_id, slots in sorted(plain.items(), key=lambda item: found[item[1][0]]["started_utc"], reverse=True):
                            f = found[slots[0]]
                            print(f"{'scan ' + str(scan_id) + ' (' + f['tag'] + ')':<38}{age_text(f['started_utc']):<10}"
                                  f"{len(slots)} chip{'s' if len(slots) > 1 else ''}: {slot_ranges(slots, list(mapping['etrocs']))}")
                    if rows:
                        print(f"\n{'Chip':<8}{'Hybrid':<12}{'Source':<36}{'Age':<10}Note")
                        for row in rows:
                            print(f"{row[0]:<8}{row[1]:<12}{row[2]:<36}{row[3]:<10}{row[4]}")
                    print()
                    if missing and args.blnw_missing == "stop":
                        raise RuntimeError(f"No usable BL/NW result in {BLNW_DB_PATH} for {missing} (--blnw-missing stop)")
                    to_scan = missing
                    show_status(f"Loaded {len(loaded)} chip{'s' if len(loaded) != 1 else ''} from the database"
                                + (f", scanning {len(missing)}" if missing else ""), "success" if loaded else "warning")

                baseline_dict = {identity: {} for identity in ids}
                nw_dict = {identity: {} for identity in ids}
                failed_pixels = {identity: [] for identity in ids}
                blnw_results = {
                    "baseline": baseline_dict,
                    "NW": nw_dict,
                    "chip_name": list(ids),
                    "failed_pixels": failed_pixels,
                    "records": [],
                    "scan_mode": BLNW_SCAN_MODE,
                    "pixels": list(scan_pixels),
                    "mapping_path": str(MAPPING_PATH),
                    "started_at": newest_loaded,
                    "completed": False,
                    "sources": blnw_sources,
                    "setup": {i: dict(SETUP_SLOTS[i]) for i in ids if i in SETUP_SLOTS},   # board / hybrid names for the plots
                }
                for identity, values in loaded.items():
                    for pixel in scan_pixels:
                        baseline, noise_width = values[pixel]
                        baseline_dict[identity][pixel] = baseline
                        nw_dict[identity][pixel] = noise_width      # NW 0 is a result; only a failed pixel is None
                        if baseline is None:
                            failed_pixels[identity].append(pixel)

                if not to_scan:
                    blnw_results["completed"] = True
                    failure_count = sum(len(failed_pixels[i]) for i in ids)
                    show_status(f"mode={BLNW_SCAN_MODE}, {len(scan_pixels)} pixels/chip, "
                                f"{failure_count} failed (skipped at thresholds)", "warning" if failure_count else "success")
                    blnw_scan_passed = True
                else:
                    blnw_save_enabled = BLNW_SAVE_RESULTS
                    blnw_output_path = None
                    scan_id = scan_tag = None
                    if blnw_save_enabled:
                        BLNW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                        blnw_output_path = BLNW_OUTPUT_DIR / (
                            "blnw_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".pkl"
                        )
                        if history is None:
                            history = BlnwHistory(BLNW_DB_PATH)
                        chip_info = {}
                        for identity in to_scan:
                            bus = mapping["etrocs"][identity]["i2c"]
                            try:
                                state = int(chips[identity].rd_reg("controllerState"))
                            except Exception:
                                state = None
                            chip_info[identity] = dict(SETUP_SLOTS.get(identity, {}),
                                                       i2c_route=f"{bus['lpgbt']}/M{bus['channel']}/0x{bus['address']:02X}",
                                                       elinks=build_elinks(mapping, identity), controller_state=state)
                        scan_id, scan_tag = history.start_scan(
                            chip_info, scan_mode=BLNW_SCAN_MODE, n_pixels_per_chip=len(scan_pixels),
                            system=mapping.get("system", "pathfinder"), mapping_file=str(MAPPING_PATH),
                            rate_mbps=args.rate, power_mode="unchanged" if args.skip_high_power else "high",
                            kcu_ip=args.ip, rb_id=args.rb_id, temperature_c=(SETUP or {}).get("temperature_c"),
                            note=RUN_NOTE or None, setup_file=(SETUP or {}).get("path"), setup_text=(SETUP or {}).get("text"),
                            **git_info(TAMALERO_ROOT))
                        blnw_results["scan_id"], blnw_results["scan_tag"] = scan_id, scan_tag
                    for identity in to_scan:
                        blnw_sources[identity] = ({"scan_id": scan_id, "tag": scan_tag, "source_slot": identity,
                                                   "hybrid": SETUP_SLOTS.get(identity, {}).get("hybrid"), "matched_by": "new scan"}
                                                  if scan_id is not None else {"new scan": "not saved (--no-save)"})
                    blnw_results["started_at"] = datetime.now().isoformat()

                    def save_blnw_results():
                        if not blnw_save_enabled:
                            return
                        temporary_path = blnw_output_path.with_suffix(".tmp")
                        with temporary_path.open("wb") as handle:
                            pickle.dump(blnw_results, handle)
                        temporary_path.replace(blnw_output_path)

                    save_blnw_results()
                    print(f"Scanning {len(scan_pixels)} pixels per ETROC on {len(to_scan)} ETROCs: {to_scan}")
                    if blnw_save_enabled:
                        print(f"Database: {BLNW_DB_PATH}: scan {scan_id} ({scan_tag})")
                        print(f"Pickle backup: {blnw_output_path.resolve()}")
                    else:
                        print("Local saving is disabled (--no-save); results remain in blnw_results")

                    scan_failure_count = 0
                    scan_status, scan_error = "failed", None
                    try:
                        for identity in to_scan:
                            etroc = chips[identity]
                            progress = tqdm(total=len(scan_pixels), desc=f"BL/NW scan: {identity}",
                                            unit="pixel", leave=True)
                            try:
                                for row, col in scan_pixels:
                                    record = {"chip": identity, "row": row, "col": col,
                                              "baseline": None, "noise_width": None, "error": None}
                                    driver_output = io.StringIO()
                                    progress.set_postfix(row=row, col=col,
                                                         failed=len(failed_pixels[identity]), refresh=False)
                                    try:
                                        # Retain unsolicited driver output in the result, not in the cell output.
                                        with redirect_stdout(driver_output):
                                            baseline, noise_width = etroc.auto_threshold_scan(
                                                row=row, col=col, broadcast=False,
                                                offset=1023, use=False, verbose=False,
                                            )
                                        if baseline is None or noise_width is None:
                                            raise RuntimeError("Scan returned an incomplete result")
                                        record.update(baseline=baseline, noise_width=noise_width)
                                    except Exception as exc:
                                        record["error"] = str(exc)
                                        failed_pixels[identity].append((row, col))
                                        scan_failure_count += 1
                                    record["driver_output"] = driver_output.getvalue()
                                    record["timestamp"] = datetime.now().isoformat()
                                    baseline_dict[identity][(row, col)] = record["baseline"]
                                    nw_dict[identity][(row, col)] = record["noise_width"]
                                    blnw_results["records"].append(record)
                                    if scan_id is not None:
                                        history.add_pixel(scan_id, identity, row, col, record["baseline"],
                                                          record["noise_width"], record["error"], utc_text())
                                    save_blnw_results()
                                    progress.set_postfix(failed=len(failed_pixels[identity]), refresh=False)
                                    progress.update(1)
                            finally:
                                progress.close()
                        blnw_results["completed"] = True
                        scan_status = "completed"
                    except KeyboardInterrupt:
                        scan_status, scan_error = "interrupted", "stopped by user (Ctrl+C)"
                        raise
                    except Exception as exc:
                        scan_error = f"{type(exc).__name__}: {exc}"
                        raise
                    finally:
                        blnw_results["last_saved_at"] = datetime.now().isoformat()
                        save_blnw_results()
                        if scan_id is not None:
                            try:
                                history.finish_scan(scan_id, scan_status, scan_error)
                                print(f"Database: scan {scan_id} ({scan_tag}) {scan_status}")
                            except Exception as exc:
                                print(f"[WARNING] Could not finish scan {scan_id} in the database: {exc}")

                    failure_count = sum(len(failed_pixels[i]) for i in to_scan)
                    show_status(f"BL/NW scan finished: {len(blnw_results['records'])} pixels, "
                                f"{failure_count} failed", "error" if failure_count else "success")
                    for identity in to_scan:
                        count = len(failed_pixels[identity])
                        show_status(f"{identity}: {len(scan_pixels) - count}/{len(scan_pixels)} pixels passed",
                                    "warning" if count else "success")
                    if failure_count:
                        raise RuntimeError(f"{failure_count} pixels failed; inspect failed_pixels and blnw_results")
                    blnw_scan_passed = True
            finally:
                if history is not None:
                    history.close()

            # Notebook code cell 32
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    if not args.no_plots:
        while True:
            try:
                announce('7.2. BL/NW figures', 'Display maps and applicable histograms unless --no-plots is set.', 'A plot window may block execution; close it to continue.')
                if not args.no_plots:
                    show_blnw_plots(blnw_results, mapping)
            except Exception as exc:
                if not args.interactive:
                    raise
                print(f'[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}')
                if workflow_menu(locals(), args, failed=True) == 'retry':
                    continue
                return
            if args.step:
                action = workflow_menu(locals(), args)
                if action == 'retry':
                    continue
                if action != 'continue':
                    return
            break
    if args.stage == 'blnw':
        print('BL/NW stage complete. Review scan failures and figures. Use --stage qinj for a new run including initialization and a fresh scan.', flush=True)
        if args.interactive:
            interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == 'pathfinder_mapping.yaml', mapping=mapping, chips=chips, ids=ids, blnw_results=locals().get("blnw_results"))
        return
    while True:
        try:
            announce('8. Pixel thresholds', 'Apply baseline-derived DAC thresholds and activate scanned pixels.', 'Threshold configuration must complete before acquisition.')
            import time

            THRESHOLD_OFFSET = args.offset   # DAC code; threshold = baseline + this offset
            L1A_DELAY_DEFAULT = args.l1a_delay

            # Full-range TOA/TOT/Cal trigger- and data-path windows: accept every hit
            # instead of filtering by pulse shape. Narrow these later if you actually
            # want TOA/TOT/Cal-based selection.
            TOA_RANGE = (0, 0x3ff)
            TOT_RANGE = (0, 0x1ff)
            CAL_RANGE = (0, 0x3ff)

            if not basic_checks_passed:
                raise RuntimeError("Complete the E-link lock check (6) successfully before configuring thresholds")
            if not blnw_scan_passed:
                raise RuntimeError("Complete the BL/NW scan before configuring thresholds")


            def configure_thresholds(chips, blnw_results, offset=THRESHOLD_OFFSET,
                                      l1a_delay=L1A_DELAY_DEFAULT, reset_first=False,
                                      toa_range=TOA_RANGE, tot_range=TOT_RANGE, cal_range=CAL_RANGE):
                """Apply DAC threshold (baseline + offset), activate the pixels that
                were BL/NW-scanned in section 7.1, and open their TOA/TOT/Cal trigger-
                and data-path windows. Reuses baseline values already in memory; does
                not reload from disk. A pixel with baseline=None (failed scan) is
                skipped, not assigned a threshold.

                reset_first=True calls etroc.reset() per chip, which internally also
                calls rb.rerun_bitslip() (see tamalero/ETROC.py). Re-run the link-lock
                check in section 6 afterward if you need to confirm links are still
                locked.
                """
                scan_pixels = blnw_results["pixels"]
                threshold_results = {}
                skipped_pixels = {}

                for identity, etroc in chips.items():
                    if reset_first:
                        etroc.reset()
                        time.sleep(0.1)
                        etroc.wr_reg("singlePort", 1)
                        etroc.wr_reg("disDataReadout", 1, broadcast=True)
                        etroc.wr_reg("QInjEn", 0, broadcast=True)
                        etroc.wr_reg("enable_TDC", 0, broadcast=True)
                        etroc.wr_reg("disTrigPath", 1, broadcast=True)
                        etroc.wr_reg("workMode", 0, broadcast=True)

                    applied = {}
                    skipped = []
                    for row, col in scan_pixels:
                        baseline = blnw_results["baseline"][identity][(row, col)]
                        if baseline is None:
                            skipped.append((row, col))
                            continue
                        dac = baseline + offset

                        etroc.wr_reg("workMode", 0, row=row, col=col, broadcast=False)
                        etroc.wr_reg("enable_TDC", 1, row=row, col=col, broadcast=False)
                        etroc.wr_reg("disDataReadout", 0, row=row, col=col, broadcast=False)
                        etroc.wr_reg("disTrigPath", 0, row=row, col=col, broadcast=False)
                        etroc.wr_reg("L1Adelay", L1A_TABLE.get(identity, l1a_delay), row=row, col=col, broadcast=False)
                        etroc.wr_reg("DAC", dac, row=row, col=col, broadcast=False)

                        etroc.set_trigger_TH("TOA", lower=toa_range[0], upper=toa_range[1], row=row, col=col, broadcast=False)
                        etroc.set_trigger_TH("TOT", lower=tot_range[0], upper=tot_range[1], row=row, col=col, broadcast=False)
                        etroc.set_trigger_TH("Cal", lower=cal_range[0], upper=cal_range[1], row=row, col=col, broadcast=False)
                        etroc.set_data_TH("TOA", lower=toa_range[0], upper=toa_range[1], row=row, col=col, broadcast=False)
                        etroc.set_data_TH("TOT", lower=tot_range[0], upper=tot_range[1], row=row, col=col, broadcast=False)
                        etroc.set_data_TH("Cal", lower=cal_range[0], upper=cal_range[1], row=row, col=col, broadcast=False)

                        applied[(row, col)] = {"baseline": baseline, "dac": dac}

                    threshold_results[identity] = applied
                    skipped_pixels[identity] = skipped
                    level = "warning" if skipped else "success"
                    show_status(f"{identity}: threshold applied to {len(applied)} pixels "
                                f"(offset={offset}, L1Adelay={L1A_TABLE.get(identity, l1a_delay)}), {len(skipped)} skipped (no baseline)", level)

                return threshold_results, skipped_pixels


            if args.stage == "cosmics":
                show_status("cosmics stage: chip-wide (broadcast) pixel configuration; only DAC is written per pixel", "info")
                threshold_results, threshold_skipped_pixels = configure_pixels_broadcast(
                    chips, blnw_results, offset=THRESHOLD_OFFSET, l1a_delay=L1A_DELAY_DEFAULT, l1a_table=L1A_TABLE,
                    toa_range=TOA_RANGE, tot_range=TOT_RANGE, cal_range=CAL_RANGE, status=show_status)
            else:
                threshold_results, threshold_skipped_pixels = configure_thresholds(chips, blnw_results)

            # Notebook code cell 38
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('9. Self-trigger configuration', 'Apply the selected trigger mask, combination logic and delay.', 'Inspect mask, lock and FC diagnostic output.')
            import time

            if not basic_checks_passed:
                raise RuntimeError("Complete the E-link lock check (6) successfully before configuring self-trigger")

            TRIGGER_DELAY_DEFAULT = args.trigger_delay


            def configure_self_trigger(rb, mapping, ids, chips, trigger_delay=TRIGGER_DELAY_DEFAULT,
                                        trigger_data_size=0x1, reset_pulses=True,
                                        trigger_board_ids=None, trigger_combination_logic=0):
                """Readout-board-level self-trigger enable.

                trigger_board_ids: which board(s) generate the self-trigger, used to
                compute TRIG_ENABLE_MASK. Independent from `ids` (which boards are read
                out) - a board can be read out without being a trigger source. Defaults
                to only the first selected board.
                """

                if trigger_combination_logic not in (0, 1):
                    raise ValueError("Trigger combination must be 0 (OR) or 1 (AND)")

                if trigger_board_ids is None:
                    trigger_board_ids = [ids[0]]

                if reset_pulses:
                    rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.LINK_RESET_PULSE", 0x1)
                    rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.ECR_PULSE", 0x1)
                    rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.BC0_PULSE", 0x1)

                trigger_enable_mask = build_trigger_mask(mapping, trigger_board_ids)

                rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.TRIG_ENABLE_MASK", trigger_enable_mask)
                rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.TRIG_COMBINATION_LOGIC", trigger_combination_logic)
                rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.TRIG_DATA_SIZE", trigger_data_size)
                rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.TRIG_DLY_SEL", trigger_delay)

                show_status(f"Trigger board(s): {trigger_board_ids}", "info")
                show_status(f"TRIG_ENABLE_MASK: 0x{trigger_enable_mask:X}", "info")
                show_status(f"TRIG_DATA_SIZE: {trigger_data_size}", "info")
                show_status(f"TRIG_DLY_SEL: {trigger_delay}", "info")
                time.sleep(0.1)

                for identity in ids:
                    for bank, elinks in build_elinks(mapping, identity).items():
                        for elink in elinks:
                            locked = rb.etroc_locked(elink, slave=(bank == 1))
                            print(f"{identity} elink {elink} (bank {bank}): locked={locked}")
                            if not locked:
                                show_status(f"{identity} elink {elink} not locked, re-running bitslip", "warning")
                                rb.rerun_bitslip()
                                time.sleep(0.5)
                                locked = rb.etroc_locked(elink, slave=(bank == 1))
                                print(f"{identity} elink {elink}: locked={locked} (after re-lock)")
                                if not locked:
                                    raise RuntimeError(f"{identity} elink {elink} FAILED to lock after self-trigger setup")

                show_status("Self-trigger configured", "success")
                # FC status: read invalidFCCount twice; unchanged means no new invalid
                # fast commands. A constant nonzero count is not an error.
                for identity, etroc in chips.items():
                    first = etroc.get_invalidFCCount()
                    time.sleep(0.5)
                    second = etroc.get_invalidFCCount()
                    fc_status = second == first
                    clk_delay = etroc.rd_reg("fcClkDelayEn")
                    data_delay = etroc.rd_reg("fcDataDelayEn")
                    print(f"{identity}: FC status={fc_status}, FC delay: clk={clk_delay}, data={data_delay}"
                          + ("" if fc_status else f" (invalid FC count {first} -> {second})"))


            configure_self_trigger(rb, mapping, ids, chips, trigger_delay=TRIGGER_DELAY_DEFAULT, trigger_board_ids=trigger_ids, trigger_combination_logic=TRIGGER_COMBINATION_LOGIC, trigger_data_size=args.trigger_bits)

        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            if args.stage == "cosmics" and args.inject_count:
                announce('10. QInj preparation (cosmics)',
                         f'QSel = {args.charge_fc} fC on all pixels; QInjEn is switched per pattern before each pulse.' if args.inject_mode == "pattern"
                         else f'Enable injection on the 4 corner pixels of every ETROC ({args.charge_fc} fC).',
                         'All other pixels keep QInjEn=0.')
            elif args.stage == "cosmics":
                announce('10. QInj preparation - SKIPPED (cosmics stage)', 'No charge injection: QInjEn stays 0 on every pixel.', 'The pixels trigger on real particles only.')
            else:
                announce('10. QInj preparation', 'Enable injection on calibrated pixels.', 'No automatic trigger/FC delay tuning is performed.')
            import time
            from datetime import datetime, timezone
            from tamalero.FIFO import FIFO
            from tamalero.DataFrame import DataFrame   # adjust the import path if DataFrame lives elsewhere in this driver

            if not basic_checks_passed:
                raise RuntimeError("Complete the E-link lock check (6) successfully before running charge injection")

            QINJ_COUNT_DEFAULT = args.qinj_count
            EMPTY_SLOT_BCID = args.empty_slot_bcid   # --empty-slot-bcid (default 500); >= 3564 disables the flashing trigger bit
            CHARGE_FC_DEFAULT = args.charge_fc   # placeholder - confirm the injected charge (fC) used on this setup


            def enable_qinj_pixels(chips, blnw_results, charge_fc=CHARGE_FC_DEFAULT):
                """Enable charge injection on the pixels scanned in section 7.1.

                QSel selects the injected charge amplitude (QSel = charge_fc - 1, per
                the reference confChip()). QInjEn=1 turns injection on for that pixel;
                it defaults to 0 (off). Only pixels with a valid baseline (see
                configure_thresholds()) are enabled.

                QInjEn stays set on the chip until cleared - call disable_qinj_pixels()
                once you are done with charge injection on this selection, so these
                pixels don't keep responding to injection pulses during a later
                self-trigger/cosmic run.
                """
                scan_pixels = blnw_results["pixels"]
                qsel = charge_fc - 1
                enabled = {}
                for identity, etroc in chips.items():
                    count = 0
                    for row, col in scan_pixels:
                        baseline = blnw_results["baseline"][identity][(row, col)]
                        if baseline is None:
                            continue
                        etroc.wr_reg("QSel", qsel, row=row, col=col, broadcast=False)
                        etroc.wr_reg("QInjEn", 1, row=row, col=col, broadcast=False)
                        count += 1
                    enabled[identity] = count
                    show_status(f"{identity}: QInj enabled on {count} pixels (offset={QINJ_LIVE.get('offset', THRESHOLD_OFFSET)}, charge={charge_fc}fC)", "info")
                return enabled


            def disable_qinj_pixels(chips, blnw_results):
                """Turn QInjEn back off on the pixels scanned in section 7.1."""
                scan_pixels = blnw_results["pixels"]
                for identity, etroc in chips.items():
                    for row, col in scan_pixels:
                        etroc.wr_reg("QInjEn", 0, row=row, col=col, broadcast=False)
                show_status("QInj disabled on scanned pixels", "info")


            COSMIC_INJECT_PIXELS = [(0, 0), (0, 15), (15, 0), (15, 15)]    # the "sample" corners


            INJECT_PATTERNS = make_inject_patterns()


            def set_inject_pattern(index):
                """--inject-mode pattern: QInjEn on exactly the pixels of pattern 'index' (QSel was set for all pixels before)."""
                name, pixels = INJECT_PATTERNS[index % len(INJECT_PATTERNS)]
                for identity, etroc in chips.items():
                    etroc.wr_reg("QInjEn", 0, broadcast=True)
                    for row, col in sorted(pixels):
                        etroc.wr_reg("QInjEn", 1, row=row, col=col, broadcast=False)


            def set_cosmic_injection(enable):
                """Cosmics with --inject-count: QInjEn (and QSel when enabling) on the 4 corner pixels of every ETROC
                (pattern mode: QSel on all pixels, QInjEn is switched per pattern later; disabling clears QInjEn everywhere)."""
                if args.inject_mode == "pattern":
                    for identity, etroc in chips.items():
                        if enable:
                            etroc.wr_reg("QSel", args.charge_fc - 1, broadcast=True)
                            show_status(f"{identity}: QSel = {args.charge_fc} fC on all pixels; QInjEn is switched per pattern", "info")
                        etroc.wr_reg("QInjEn", 0, broadcast=True)
                    return
                for identity, etroc in chips.items():
                    for row, col in COSMIC_INJECT_PIXELS:
                        if enable:
                            etroc.wr_reg("QSel", args.charge_fc - 1, row=row, col=col, broadcast=False)
                        etroc.wr_reg("QInjEn", 1 if enable else 0, row=row, col=col, broadcast=False)
                    if enable:
                        show_status(f"{identity}: QInj enabled on {len(COSMIC_INJECT_PIXELS)} corner pixels ({args.charge_fc} fC)", "info")


            if args.stage == "cosmics":
                qinj_enabled_pixels = {}   # QInjEn=0 was already written to every pixel (broadcast) in Step 8
                if args.inject_count:
                    set_cosmic_injection(True)
                    if args.inject_mode == "pattern":
                        for index in range(min(args.inject_count, len(INJECT_PATTERNS))):
                            name, pixels = INJECT_PATTERNS[index]
                            print(f"Pattern {index} ({name}, {len(pixels)} pixels):\n{pattern_text(pixels)}\n", flush=True)
            else:
                qinj_enabled_pixels = enable_qinj_pixels(chips, blnw_results, charge_fc=CHARGE_FC_DEFAULT)


            def run_charge_injection_test(chips, qinj_count=QINJ_COUNT_DEFAULT,
                                           empty_slot_bcid=EMPTY_SLOT_BCID,
                                           report_interval=10, max_iterations=1,
                                           show_per_elink=True, print_records=False):
                """Self-triggered charge-injection (QInj) readout test.

                Assumes configure_thresholds() and configure_self_trigger() have already
                run (DAC/L1Adelay applied, TRIG_ENABLE_MASK/TRIG_DLY_SEL set, links
                locked). This function only sets emptySlotBCID, drives the FIFO and
                injection pulse, and reads back events.
                """
                df = DataFrame()
                fifo = FIFO(rb)
                fifo.reset()
                rb.reset_data_error_count()
                configure_readout_links(rb, mapping, list(chips))
                rb.rerun_bitslip()
                if not all(item["all_locked"] for item in check_links(rb, mapping, list(chips)).values()):
                    raise RuntimeError("Link lock lost during QInj preparation; no injection sent")
                fifo.use_etroc_data()
                time.sleep(0.1)

                rb.enable_etroc_trigger()
                time.sleep(0.1)

                for identity, etroc in chips.items():
                    etroc.wr_reg("emptySlotBCID", empty_slot_bcid)
                    readback = etroc.rd_reg("emptySlotBCID")
                    readback = int(readback.value() if hasattr(readback, "value") else readback)
                    if readback != empty_slot_bcid:
                        raise RuntimeError(f"{identity}: emptySlotBCID read back {readback}, wrote {empty_slot_bcid}")

                trigger_cnt = 0
                hit_counter = 0
                trailer_cnt = 0
                ea_clean = 0
                ea_issue = 0

                # Per-E-link bookkeeping (added; does not change the totals above).
                # The E-link number in an event word is 28 * bank + lpGBT elink
                # (DAQ lpGBT 0..27, TRIG lpGBT 28..55), e.g. TRIG E4 -> 32, E10 -> 38.
                elink_names = {}
                for identity in chips:
                    for bank, elinks in build_elinks(mapping, identity).items():
                        for e in elinks:
                            elink_names[28 * bank + e] = identity
                per_elink = {n: {"header": 0, "data": 0, "trailer": 0} for n in elink_names}
                records = {n: [] for n in elink_names}
                unexpected_elinks = {}

                start_time = datetime.now(timezone.utc)
                last_report_time = time.time()

                rb.kcu.write_node(f"READOUT_BOARD_{rb.rb}.EVENT_CNT_RESET", 0x1)
                fifo.send_Qinj_only(count=qinj_count)  # one burst, shared by enabled pixels
                time.sleep(1)
                event_cnt = rb.kcu.read_node(f"READOUT_BOARD_{rb.rb}.EVENT_CNT").value()
                show_status(f"Event count in 1 second: {event_cnt}", "info")
                time.sleep(0.01)

                # Expected elinks computed from the mapping instead of hardcoded, so this
                # works regardless of which/how many boards are selected.
                expected_elinks = set()
                for identity in chips:
                    for bank, elinks in build_elinks(mapping, identity).items():
                        expected_elinks.update(28 * bank + e for e in elinks)

                for iteration in range(max_iterations):
                    try:
                        print(f"Occupancy: {fifo.get_occupancy()}")
                        data = fifo.pretty_read(df)
                        time.sleep(0.1)  # slow down DAQ to avoid uhal UDP errors

                        if len(data) > 0:
                            flashing_headers = {}
                            for event in data:
                                if (event and len(event) >= 2 and event[0] in ("header", "data", "trailer")
                                        and isinstance(event[1], dict) and "elink" in event[1]):
                                    n = event[1]["elink"]
                                    if n not in elink_names:
                                        # Not an E-link of the selected ETROCs: do not count or print it here.
                                        unexpected_elinks[n] = unexpected_elinks.get(n, 0) + 1
                                        continue
                                    per_elink[n][event[0]] += 1
                                    records[n].append(event)
                                if event and len(event) >= 2:
                                    if event[0] == "header":
                                        if print_records:
                                            pass  # Complete records are printed by E-link below.
                                        trigger_cnt += 1
                                        if int(event[1]["bcid"]) == 1:
                                            flashing_headers[event[1]["elink"]] = event
                                    elif event[0] == "data":
                                        if print_records:
                                            pass  # Complete records are printed by E-link below.
                                        if event[1]["ea"] == 0:
                                            ea_clean += 1
                                        else:
                                            show_status("ea is not 0", "error")
                                            ea_issue += 1
                                        hit_counter += 1
                                    elif event[0] == "trailer":
                                        trailer_cnt += 1

                            if expected_elinks.issubset(flashing_headers.keys()):
                                show_status(f"Flashing bit detected on all {len(expected_elinks)} expected elinks", "success")
                                for elink in sorted(flashing_headers.keys()):
                                    print(f"  elink {elink}: {flashing_headers[elink]}")

                        time.sleep(0.1)
                        current_time = time.time()
                        if current_time - last_report_time >= report_interval:
                            elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
                            print(f"\n--- Status Report ---")
                            print(f"Running time: {elapsed:.1f} s")
                            print(f"Total hits: {hit_counter}")
                            print(f"Trigger count: {trigger_cnt}")
                            print(f"Trailer count: {trailer_cnt}")
                            last_report_time = current_time
                        time.sleep(0.05)

                    except Exception as exc:
                        show_status(f"Data acquisition error: {exc}", "error")
                        raise  # UDP/read errors invalidate this acquisition; do not report a partial success.

                current_mask = rb.kcu.read_node(f"READOUT_BOARD_{rb.rb}.TRIG_ENABLE_MASK").value()
                show_status(f"Readback TRIG_ENABLE_MASK: 0x{current_mask:X}", "info")
                show_status(f"Total hits: {hit_counter}, trigger count: {trigger_cnt}, trailer count: {trailer_cnt}", "info")
                if hit_counter:
                    show_status(f"ea clean: {ea_clean}, ea issue: {ea_issue}",
                                "success" if ea_issue == 0 else "warning")

                if show_per_elink:
                    print("\nPer E-link (header / data / trailer):")
                    print(f"  {'E-link':>6}  {'ETROC':<8} {'header':>7} {'data':>7} {'trailer':>8}")
                    for n in sorted(per_elink):
                        c = per_elink[n]
                        print(f"  {n:>6}  {elink_names.get(n, '?'):<8} {c['header']:>7} {c['data']:>7} {c['trailer']:>8}")
                    silent = [n for n in elink_names if not any(per_elink[n].values())]
                    if silent:
                        show_status("No packets at all from E-link(s): "
                                    + ", ".join(f"{n} ({elink_names[n]})" for n in sorted(silent)), "warning")
                if unexpected_elinks:
                    show_status("Ignored packets from E-links outside the selection: "
                                + ", ".join(f"{n} (x{c})" for n, c in sorted(unexpected_elinks.items())), "warning")
                if print_records:
                    for n in sorted(records):
                        print(f"\n===== E-link {n} ({elink_names.get(n, '?')}): {len(records[n])} records =====")
                        if not records[n]:
                            print("No records")
                        for item in records[n]:
                            print(item)

                return {
                    "trigger_cnt": trigger_cnt,
                    "hit_counter": hit_counter,
                    "trailer_cnt": trailer_cnt,
                    "ea_clean": ea_clean,
                    "ea_issue": ea_issue,
                    "per_elink": per_elink,
                    "records": records,
                    "elink_names": elink_names,
                }


            def interactive_acquire(charge, count, reads, records):
                current = check_links(rb, mapping, ids)
                if not all(result["all_locked"] for result in current.values()):
                    raise RuntimeError("Selected links are not locked; use compare/phase diagnostics before QInj")
                enable_qinj_pixels(chips, blnw_results, charge_fc=charge)
                result = run_charge_injection_test(chips, qinj_count=count,
                                                   max_iterations=reads, print_records=records)
                result["settings"] = {"charge_fc": charge, "qinj_count": count, "fifo_reads": reads,
                                      "offset": QINJ_LIVE.get("offset", THRESHOLD_OFFSET)}
                result.update(RUN_RECORD, blnw_sources=blnw_results.get("sources"))
                return result


            def apply_threshold_offset(offset):
                """Set DAC = baseline + offset on the scanned pixels and read it back.

                Only the DAC is written. Every final code is checked (0..1023) before the
                first write, so a bad offset changes nothing.
                """
                if not 0 <= offset <= 1023:
                    raise ValueError("offset must be 0..1023")
                plan = []
                for identity, etroc in chips.items():
                    for row, col in blnw_results["pixels"]:
                        baseline = blnw_results["baseline"][identity][(row, col)]
                        if baseline is None:
                            continue
                        if not 0 <= baseline + offset <= 1023:
                            raise ValueError(f"{identity} pixel ({row},{col}): baseline {baseline} + offset {offset} is outside 0..1023; nothing written")
                        plan.append((identity, etroc, row, col, baseline + offset))
                for identity, etroc, row, col, dac in plan:
                    etroc.wr_reg("DAC", dac, row=row, col=col, broadcast=False)
                bad = []
                for identity, etroc, row, col, dac in plan:
                    got = int(etroc.rd_reg("DAC", row=row, col=col))
                    if got != dac:
                        bad.append(f"{identity} ({row},{col}): wrote {dac}, read {got}")
                if bad:
                    raise RuntimeError("DAC readback mismatch: " + "; ".join(bad[:5]))
                show_status(f"Threshold offset {offset}: DAC written and verified on {len(plan)} pixels", "success")
                return len(plan)


            def apply_qinj_charge(charge):
                """Set QSel for the new charge on the scanned pixels (QInjEn stays as it is)."""
                enable_qinj_pixels(chips, blnw_results, charge_fc=charge)

        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            if args.stage == "cosmics":
                announce("11. Cosmic data acquisition",
                         (f"Self-triggered, {args.inject_count} {'patterned' if args.inject_mode == 'pattern' else 'random'} injections" if args.inject_count else "Self-triggered, no injection")
                         + f", {args.duration} s, new file every {args.chunk_seconds} s.",
                         "Ctrl+C stops cleanly and closes the files; retry starts a new run folder.")
            else:
                announce("11. Data Acquisition", "Use current prepared settings.", "Errors return to debugging; retry resends an injection burst and resets FIFO.")
            if args.stage == "cosmics":
                run_number, cosmic_dir = new_cosmic_run_folder(results_path("cosmics", args.scan_output))
                show_status(f"Run {run_number}: {cosmic_dir}", "info")
                cosmic_info = {"stage": "cosmics", **RUN_RECORD, "etrocs": list(chips), "trigger_etrocs": list(trigger_ids),
                               "trigger_logic": args.trigger_logic, "trigger_bits": args.trigger_bits,
                               "trigger_delay": args.trigger_delay, "l1a_delay": args.l1a_delay, "l1a_table": dict(L1A_TABLE),
                               "threshold_offset": QINJ_LIVE.get("offset", THRESHOLD_OFFSET), "rate_mbps": args.rate,
                               "pixels": "all", "blnw_load": args.blnw_load, "blnw_sources": blnw_results.get("sources")}
                inject_labels, inject_prepare = None, None
                if args.inject_count:
                    cosmic_info["injection"] = {"count": args.inject_count, "charge_fc": args.charge_fc, "mode": args.inject_mode,
                                                "pixels": COSMIC_INJECT_PIXELS, "etrocs": list(chips)}
                    if args.inject_mode == "pattern":
                        inject_labels = [INJECT_PATTERNS[i % len(INJECT_PATTERNS)][0] for i in range(args.inject_count)]
                        inject_prepare = set_inject_pattern
                        cosmic_info["injection"]["pixels"] = {name: sorted(pixels) for name, pixels in INJECT_PATTERNS}
                try:
                    run_cosmic_acquisition(
                        rb, mapping, chips, duration=args.duration, chunk_seconds=args.chunk_seconds, output_dir=cosmic_dir, run_number=run_number,
                        read_interval=args.read_interval, info=cosmic_info, inject_count=args.inject_count,
                        inject_mode=args.inject_mode, inject_prepare=inject_prepare, inject_labels=inject_labels)
                finally:
                    if args.inject_count:
                        try:
                            set_cosmic_injection(False)     # QInjEn back to 0 on the corner pixels
                        except Exception as exc:
                            print(f"[WARNING] Could not turn QInjEn off on the corner pixels: {exc}", flush=True)
            else:
                qinj_results = run_charge_injection_test(chips, qinj_count=QINJ_COUNT_DEFAULT,
                                                        max_iterations=args.fifo_reads, print_records=args.print_records)
                qinj_results.update(RUN_RECORD, blnw_sources=blnw_results.get("sources"))
                save_diagnostic(results_path("qinj", args.scan_output), "qinj", qinj_results)

            # Uncomment once you're done running charge injection on this selection,
            # so these pixels stop responding to injection pulses in later runs:
            # disable_qinj_pixels(chips, blnw_results)

            # Notebook code cell 42
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break
    while True:
        try:
            announce('12. End of test', 'Mask the declared readout banks using the notebook cleanup step.', 'This does not power down chips or disable every external trigger source.')
            configure_readout_links(rb, mapping, [])
            print(f"Basic checks passed: {basic_checks_passed}")
            show_status("All declared readout banks are masked", "info")

            print("QInj workflow finished; declared data links are masked. Review readout results above.", flush=True)
            if args.interactive:
                interactive_checks(kcu, rb, pathfinder_profile=Path(MAPPING_PATH).name == "pathfinder_mapping.yaml",
                                       mapping=mapping, chips=chips, ids=ids,
                                       qinj_context={"pixels": blnw_results["pixels"], "charge_fc": QINJ_LIVE.get("charge_fc", args.charge_fc),
                                                     "offset": QINJ_LIVE.get("offset", args.offset), "qinj_count": args.qinj_count, "l1a_delay": args.l1a_delay, "empty_slot_bcid": args.empty_slot_bcid,
                                                     "acquire": interactive_acquire, "set_offset": apply_threshold_offset,
                                                     "set_charge": apply_qinj_charge}, output_dir=args.scan_output, blnw_results=locals().get("blnw_results"))
        except Exception as exc:
            if not args.interactive:
                raise
            print(f"[FAILED] {CURRENT_STEP}: {type(exc).__name__}: {exc}")
            if workflow_menu(locals(), args, failed=True) == "retry":
                continue
            return
        if args.step:
            action = workflow_menu(locals(), args)
            if action == "retry":
                continue
            if action != "continue":
                return
        break


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        main(args)
    except KeyboardInterrupt:
        print(f"\n[STOPPED] Interrupted during: {CURRENT_STEP}", flush=True)
        print("Hardware is not automatically restored. Inspect its state before restarting.", flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\n[FAILED] Step: {CURRENT_STEP}", flush=True)
        print(f"Reason: {type(exc).__name__}: {exc}", flush=True)
        print("No later stage will run. Keep the traceback below for diagnosis.", flush=True)
        raise


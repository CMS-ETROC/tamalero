"""BL/NW history database for the Pathfinder test (SQLite).

One file (default pathfinder/results/blnw/baseline_history.sqlite) holds every
BL/NW scan, appended over time. Three tables:

    scans       one row per scan session (Step 7.1 of one run)
    scan_chips  one row per chip of a scan (slot, board, hybrid, HV, summary)
    pixels      one row per scanned pixel (baseline / noise_width; NULL = failed)

A scan has a number (scan_id, unique in this file) and a time tag
(YYYYMMDDTHHMMSSZ, unique across machines). It is written while it runs:
status "running" first, then "completed", "failed" or "interrupted"; only
completed scans are used for loading.

Noise width 0 is a valid result and is stored as 0. Only a failed pixel has
NULL baseline / noise_width (and an error text).

This module does not access hardware.
"""

import json
import math
import re
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 1
TAG_FORMAT = "%Y%m%dT%H%M%SZ"
TAG_PATTERN = re.compile(r"\d{8}T\d{6}Z")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    scan_id           INTEGER PRIMARY KEY,
    tag               TEXT NOT NULL UNIQUE,
    started_utc       TEXT NOT NULL,
    finished_utc      TEXT,
    status            TEXT NOT NULL,
    scan_mode         TEXT,
    n_pixels_per_chip INTEGER,
    system            TEXT,
    mapping_file      TEXT,
    rate_mbps         INTEGER,
    power_mode        TEXT,
    kcu_ip            TEXT,
    rb_id             INTEGER,
    git_commit        TEXT,
    git_branch        TEXT,
    git_dirty         INTEGER,
    temperature_c     REAL,
    note              TEXT,
    setup_file        TEXT,
    setup_text        TEXT,
    error             TEXT
);
CREATE TABLE IF NOT EXISTS scan_chips (
    scan_id           INTEGER NOT NULL REFERENCES scans(scan_id),
    slot              TEXT NOT NULL,
    board             TEXT,
    hybrid            TEXT,
    hv_v              REAL,
    i2c_route         TEXT,
    elinks            TEXT,
    controller_state  INTEGER,
    n_ok              INTEGER,
    n_failed          INTEGER,
    bl_mean           REAL,
    bl_std            REAL,
    nw_mean           REAL,
    nw_std            REAL,
    PRIMARY KEY (scan_id, slot)
);
CREATE TABLE IF NOT EXISTS pixels (
    scan_id             INTEGER NOT NULL,
    slot                TEXT NOT NULL,
    row                 INTEGER NOT NULL,
    col                 INTEGER NOT NULL,
    baseline            INTEGER,
    noise_width         INTEGER,
    error               TEXT,
    pixel_timestamp_utc TEXT,
    PRIMARY KEY (scan_id, slot, row, col),
    FOREIGN KEY (scan_id, slot) REFERENCES scan_chips(scan_id, slot)
);
CREATE INDEX IF NOT EXISTS scan_chips_hybrid ON scan_chips(hybrid);
CREATE INDEX IF NOT EXISTS scan_chips_slot ON scan_chips(slot);
"""

_SCAN_FIELDS = ("scan_mode", "n_pixels_per_chip", "system", "mapping_file", "rate_mbps", "power_mode",
                "kcu_ip", "rb_id", "git_commit", "git_branch", "git_dirty", "temperature_c", "note",
                "setup_file", "setup_text")
_CHIP_FIELDS = ("board", "hybrid", "hv_v", "i2c_route", "elinks", "controller_state")


def utc_now():
    return datetime.now(timezone.utc)


def utc_text(moment=None):
    """UTC time as 'YYYY-MM-DD HH:MM:SS.mmm' (sorts correctly as text)."""
    return (moment or utc_now()).replace(tzinfo=None).isoformat(sep=" ", timespec="milliseconds")


def git_info(repo):
    """{"git_commit", "git_branch", "git_dirty"} of the repository; None values if git is unavailable.
    Untracked files (e.g. results) do not count as dirty."""
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              timeout=5, check=True).stdout.strip()
    try:
        return {"git_commit": run("rev-parse", "--short", "HEAD"),
                "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
                "git_dirty": int(bool(run("status", "--porcelain", "--untracked-files=no")))}
    except Exception:
        return {"git_commit": None, "git_branch": None, "git_dirty": None}


# --------------------------------------------------------------------------- setup file

def load_setup(path, mapping):
    """Read the setup file: what is plugged in each slot and the conditions.

        note: dark box closed          # optional
        temperature_c: -25             # optional
        daughters:
          D0:
            board: DC-07               # daughter board in slot D0 (optional)
            hybrids:
              H1: {name: HYB-112, hv_v: 150}

    Other top-level keys are allowed; the whole text is stored with every scan.
    Returns {"path", "text", "note", "temperature_c", "slots": {slot: {"board", "hybrid", "hv_v"}}}.
    Slots must exist in the mapping and a hybrid name may appear only once.
    """
    import yaml
    from pathfinder_control import UniqueKeyLoader     # rejects duplicate keys
    path = Path(path).expanduser()
    text = path.read_text(encoding="utf-8")
    data = yaml.load(text, Loader=UniqueKeyLoader) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the setup file must be a mapping")
    temperature = data.get("temperature_c")
    if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, (int, float))):
        raise ValueError(f"{path}: temperature_c must be a number")
    note = data.get("note")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"{path}: note must be text")
    daughters = data.get("daughters") or {}
    if not isinstance(daughters, dict):
        raise ValueError(f"{path}: daughters must be a mapping like D0: {{board: ..., hybrids: ...}}")
    slots, names = {}, {}
    for dkey, dcfg in daughters.items():
        if not isinstance(dkey, str) or not re.fullmatch(r"D\d+", dkey):
            raise ValueError(f"{path}: daughter key {dkey!r} must look like D0")
        dcfg = dcfg or {}
        if not isinstance(dcfg, dict) or set(dcfg) - {"board", "hybrids"}:
            raise ValueError(f"{path}: {dkey} may only have 'board' and 'hybrids'")
        board = dcfg.get("board")
        if board is not None and not isinstance(board, str):
            board = str(board)
        hybrids = dcfg.get("hybrids") or {}
        if not isinstance(hybrids, dict):
            raise ValueError(f"{path}: {dkey}.hybrids must be a mapping like H1: {{name: ..., hv_v: ...}}")
        declared = [i for i, cfg in mapping["etrocs"].items() if f"D{cfg['daughter']}" == dkey]
        if not declared:
            raise ValueError(f"{path}: {dkey} is not a daughter card of the mapping")
        for slot in declared:                              # board name applies to every hybrid slot of the card
            slots.setdefault(slot, {"board": board, "hybrid": None, "hv_v": None})
        for hkey, hcfg in hybrids.items():
            if not isinstance(hkey, str) or not re.fullmatch(r"H\d+", hkey):
                raise ValueError(f"{path}: {dkey} hybrid key {hkey!r} must look like H1")
            slot = dkey + hkey
            if slot not in mapping["etrocs"]:
                raise ValueError(f"{path}: {slot} is not in the mapping")
            hcfg = hcfg or {}
            if not isinstance(hcfg, dict) or set(hcfg) - {"name", "hv_v"}:
                raise ValueError(f"{path}: {slot} may only have 'name' and 'hv_v'")
            name, hv = hcfg.get("name"), hcfg.get("hv_v")
            if name is not None:
                name = str(name)
                if name in names:
                    raise ValueError(f"{path}: hybrid name {name!r} is used for both {names[name]} and {slot}")
                names[name] = slot
            if hv is not None and (isinstance(hv, bool) or not isinstance(hv, (int, float))):
                raise ValueError(f"{path}: {slot}.hv_v must be a number")
            slots[slot].update(hybrid=name, hv_v=hv)
    return {"path": str(path), "text": text, "note": note, "temperature_c": temperature, "slots": slots}


# --------------------------------------------------------------------------- database

class BlnwHistory:
    """The BL/NW history database. Use as a context manager or call close()."""

    def __init__(self, path, read_only=False):
        """read_only: open an existing file without writing to it (no schema setup), e.g. for plotting."""
        self.path = Path(path).expanduser()
        if read_only:
            self.conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            self.conn.row_factory = sqlite3.Row
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                self.conn.close()
                raise RuntimeError(f"{self.path}: schema version {version}, this code knows {SCHEMA_VERSION}"
                                   + (" (not a BL/NW history file?)" if version == 0 else ""))
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, SCHEMA_VERSION):
            raise RuntimeError(f"{self.path}: schema version {version}, this code knows {SCHEMA_VERSION}")
        self.conn.executescript(_SCHEMA)
        self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- writing

    def start_scan(self, chips, **meta):
        """Create a scan (status 'running') and its chips. Returns (scan_id, tag).

        chips: {slot: {"board", "hybrid", "hv_v", "i2c_route", "elinks", "controller_state"}} (all optional).
        meta: scan columns (scan_mode, n_pixels_per_chip, system, ..., note, setup_text).
        """
        unknown = set(meta) - set(_SCAN_FIELDS)
        if unknown:
            raise ValueError(f"unknown scan fields: {sorted(unknown)}")
        if not chips:
            raise ValueError("a scan needs at least one chip")
        moment = utc_now()
        with self.conn:
            while True:                       # the tag has one-second resolution: keep it unique in this file
                tag = moment.strftime(TAG_FORMAT)
                if not self.conn.execute("SELECT 1 FROM scans WHERE tag = ?", (tag,)).fetchone():
                    break
                moment += timedelta(seconds=1)
            columns = ["tag", "started_utc", "status", *meta]
            cursor = self.conn.execute(
                f"INSERT INTO scans ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
                [tag, utc_text(), "running", *meta.values()])
            scan_id = cursor.lastrowid
            for slot, info in chips.items():
                info = dict(info or {})
                if "elinks" in info and not isinstance(info["elinks"], (str, type(None))):
                    info["elinks"] = json.dumps(info["elinks"])
                values = [info.get(f) for f in _CHIP_FIELDS]
                self.conn.execute(
                    f"INSERT INTO scan_chips (scan_id, slot, {', '.join(_CHIP_FIELDS)}) VALUES (?, ?, {', '.join('?' * len(_CHIP_FIELDS))})",
                    [scan_id, slot, *values])
        return scan_id, tag

    def add_pixel(self, scan_id, slot, row, col, baseline, noise_width, error=None, timestamp=None):
        """Store one pixel (committed at once, so a crash keeps everything measured so far).
        A failed pixel has baseline and noise_width None. noise_width 0 is a result, not a failure."""
        if (baseline is None) != (noise_width is None):
            raise ValueError(f"{slot} ({row},{col}): baseline and noise_width must both be set or both be None")
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO pixels (scan_id, slot, row, col, baseline, noise_width, error, pixel_timestamp_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (scan_id, slot, int(row), int(col),
                 None if baseline is None else int(baseline), None if noise_width is None else int(noise_width),
                 error, timestamp or utc_text()))

    def finish_scan(self, scan_id, status, error=None):
        """Set the final status (completed / failed / interrupted) and the per-chip summary."""
        if status not in ("completed", "failed", "interrupted"):
            raise ValueError(f"invalid final status {status!r}")
        with self.conn:
            for chip in self.conn.execute("SELECT slot FROM scan_chips WHERE scan_id = ?", (scan_id,)).fetchall():
                rows = self.conn.execute("SELECT baseline, noise_width FROM pixels WHERE scan_id = ? AND slot = ?",
                                         (scan_id, chip["slot"])).fetchall()
                ok = [(r["baseline"], r["noise_width"]) for r in rows if r["baseline"] is not None]
                bl = _mean_std([b for b, _ in ok])
                nw = _mean_std([n for _, n in ok])
                self.conn.execute(
                    "UPDATE scan_chips SET n_ok = ?, n_failed = ?, bl_mean = ?, bl_std = ?, nw_mean = ?, nw_std = ? "
                    "WHERE scan_id = ? AND slot = ?",
                    (len(ok), len(rows) - len(ok), *bl, *nw, scan_id, chip["slot"]))
            self.conn.execute("UPDATE scans SET status = ?, finished_utc = ?, error = ? WHERE scan_id = ?",
                              (status, utc_text(), error, scan_id))

    # ---- reading

    def scan(self, ref):
        """The scans row for a scan number (int or digits) or a time tag; None if not found."""
        ref = str(ref).strip()
        if ref.isdigit():
            return self.conn.execute("SELECT * FROM scans WHERE scan_id = ?", (int(ref),)).fetchone()
        if TAG_PATTERN.fullmatch(ref):
            return self.conn.execute("SELECT * FROM scans WHERE tag = ?", (ref,)).fetchone()
        raise ValueError(f"{ref!r} is neither a scan number nor a time tag like 20261213T153000Z")

    def pixel_values(self, scan_id, slot):
        """{(row, col): (baseline, noise_width)} of one chip of a scan; failed pixels are (None, None)."""
        rows = self.conn.execute("SELECT row, col, baseline, noise_width FROM pixels WHERE scan_id = ? AND slot = ?",
                                 (scan_id, slot)).fetchall()
        return {(r["row"], r["col"]): (r["baseline"], r["noise_width"]) for r in rows}

    def candidates(self, *, hybrid=None, slot=None, scan_id=None):
        """Completed chip results, newest first, matched by hybrid name or by slot (optionally in one scan)."""
        if (hybrid is None) == (slot is None):
            raise ValueError("give exactly one of hybrid or slot")
        where = ["s.status = 'completed'", "c.hybrid = ?" if hybrid is not None else "c.slot = ?"]
        params = [hybrid if hybrid is not None else slot]
        if scan_id is not None:
            where.append("s.scan_id = ?")
            params.append(scan_id)
        return self.conn.execute(
            "SELECT s.scan_id, s.tag, s.started_utc, s.scan_mode, c.slot, c.board, c.hybrid, c.hv_v "
            "FROM scan_chips c JOIN scans s ON s.scan_id = c.scan_id "
            f"WHERE {' AND '.join(where)} ORDER BY s.started_utc DESC, s.scan_id DESC", params).fetchall()

    def find(self, selected, pixels, *, match="name", scan_ref=None):
        """Pick the result to load for every selected chip (newest completed result per chip).

        selected: {slot: hybrid name or None} (from the setup file).
        pixels:   the pixels the run needs; a result must contain every one of them
                  (a failed pixel counts as present; it stays off later).
        match:    "name" = by hybrid name (falls back to the slot if the slot has no name), "slot" = by slot.
        scan_ref: None = newest result per chip; a scan number or tag = only that scan.
        Returns {slot: {"scan_id", "tag", "started_utc", "source_slot", "hybrid", "matched_by", "values"}
                 or {"missing": reason}}.
        """
        if match not in ("name", "slot"):
            raise ValueError("match must be 'name' or 'slot'")
        scan_id = None
        if scan_ref is not None:
            row = self.scan(scan_ref)
            if row is None:
                raise ValueError(f"scan {scan_ref} is not in {self.path}")
            if row["status"] != "completed":
                raise ValueError(f"scan {row['scan_id']} ({row['tag']}) is {row['status']}, not completed")
            scan_id = row["scan_id"]
        needed = set(map(tuple, pixels))
        result = {}
        for slot, name in selected.items():
            by_name = match == "name" and name is not None
            found = None
            for cand in self.candidates(**({"hybrid": name} if by_name else {"slot": slot}), scan_id=scan_id):
                values = self.pixel_values(cand["scan_id"], cand["slot"])
                if needed <= set(values):
                    found = {"scan_id": cand["scan_id"], "tag": cand["tag"], "started_utc": cand["started_utc"],
                             "source_slot": cand["slot"], "hybrid": cand["hybrid"],
                             "matched_by": "name" if by_name else "slot", "values": values}
                    break
            if found is None:
                what = f"hybrid {name}" if by_name else f"slot {slot}"
                where = f" in scan {scan_ref}" if scan_ref is not None else ""
                found = {"missing": f"no completed result for {what}{where} covering {len(needed)} pixels"}
            result[slot] = found
        return result

    def list_scans(self, limit=20):
        """The newest scans with their chips, for printing."""
        return self.conn.execute(
            "SELECT s.scan_id, s.tag, s.status, s.scan_mode, s.started_utc, "
            "group_concat(c.slot || COALESCE('=' || c.hybrid, ''), ' ') AS chips "
            "FROM scans s LEFT JOIN scan_chips c ON c.scan_id = s.scan_id "
            "GROUP BY s.scan_id ORDER BY s.started_utc DESC, s.scan_id DESC LIMIT ?", (limit,)).fetchall()


def _mean_std(values):
    if not values:
        return None, None
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def age_text(started_utc, now=None):
    """'3 h', '2 days' ... since a stored UTC time."""
    started = datetime.fromisoformat(started_utc).replace(tzinfo=timezone.utc)
    seconds = ((now or utc_now()) - started).total_seconds()
    if seconds < 3600:
        return f"{max(0, int(seconds // 60))} min"
    if seconds < 2 * 86400:
        return f"{int(seconds // 3600)} h"
    return f"{int(seconds // 86400)} days"


def slot_ranges(slots, order):
    """'D0H0..D3H3, D5H1' for slots, joining runs that are consecutive in order (the mapping's slot list)."""
    position = {slot: n for n, slot in enumerate(order)}
    chosen = sorted(slots, key=lambda s: position.get(s, len(order)))
    runs = []
    for slot in chosen:
        if runs and slot in position and position.get(runs[-1][-1]) == position[slot] - 1:
            runs[-1].append(slot)
        else:
            runs.append([slot])
    return ", ".join(run[0] if len(run) == 1 else f"{run[0]}..{run[-1]}" for run in runs)

# Pathfinder test script (`pathfinder_test.py`)

Staged bring-up and charge-injection test for the ETROC2 Pathfinder system
(KCU105 + lpGBT motherboard, DAQ lpGBT #1, TRIG lpGBT #2, daughter cards D0-D6, hybrids H0-H3).
It follows `pathfinder_test.ipynb` (sections 0-12) and uses `pathfinder_control.py`
and `pathfinder_mapping.yaml`.

> Status: the workflow has been used on the bench with short FFC cables. Behavior with long cables is untested.

## 1. Run it

Place `pathfinder_test.py` in the repository's `pathfinder/` directory and run it from the repo. All paths are relative to the repository, so nothing needs editing on another computer: the repository root is taken from the script's own location (`--repo-root` overrides it), the mapping is read from `pathfinder/`, and results go to `pathfinder/results/`. The notebook finds the repository root automatically (current directory and its parents, or the `TAMALERO_ROOT` environment variable).

```bash
python3 pathfinder/pathfinder_test.py --stage <stage> [options]
```

Typical runs (D0 H1-H3, 320 Mbps, step-by-step, full records printed).

First run: scan all 256 pixels per chip and save the BL/NW result in the BL/NW database (section 5). `--setup` names the boards and hybrids in the slots:

```bash
python pathfinder/pathfinder_test.py --stage qinj --selection '{"0": [1, 2, 3]}' --rate 320 --trigger-delay 471 --step --print-records --blnw all --setup setup.yaml
```

Later runs: load the newest saved full-matrix BL/NW result of every chip and skip the scan (chips without saved data are scanned and saved):

```bash
python pathfinder/pathfinder_test.py --stage qinj --selection '{"0": [1, 2, 3]}' --rate 320 --trigger-delay 471 --step --print-records --blnw all --setup setup.yaml --blnw-load latest
```

Defaults used above: `--offset 50`, `--qinj 15` (fC), `--qinj-cnt 1`. `--step` already opens the interactive menu after every step.

Other runs.

Offline preview, no hardware access (default):

```bash
python3 pathfinder/pathfinder_test.py
```

Full 640 Mbps run on daughter card D2: fresh BL/NW scan, one QInj burst, menu afterwards:

```bash
python3 pathfinder/pathfinder_test.py --stage qinj --selection '{"2":"all"}' --rate 640 --interactive
```

Same, but reuse the newest saved full-matrix BL/NW result (skip the scan):

```bash
python3 pathfinder/pathfinder_test.py --stage qinj --selection '{"2":"all"}' --blnw all --blnw-load latest --interactive
```

Pause after every step (menu), so you can tune before the burst is sent in Step 11:

```bash
python3 pathfinder/pathfinder_test.py --stage qinj --selection '{"2":"all"}' --step --interactive
```

`--selection` is JSON `{daughter: "all" | [hybrids]}`, e.g. `'{"1":"all","3":[1]}'` = all of D1 and H1 of D3. Default: `{"0":"all"}`.

## 2. Stages (`--stage`)

Each stage runs all earlier ones first.

| Stage | What it does |
|---|---|
| `preview` (default) | Prints the run plan only. No hardware access. |
| `motherboard` | Configures KCU/lpGBT/clocks and checks the motherboard. Stops before ETROC initialization. |
| `etroc-init` | Runs everything up to and including ETROC initialization (Step 5), then stops. Steps 5.1 and later do not run. |
| `etroc-power` | Adds ETROC communication/register checks (5.1) and high power mode (5.2, skippable), then stops before link rate/merge configuration (5.3). |
| `links` | Initializes ETROCs, sets rate/merge options and runs the E-link lock check (Step 6). |
| `eprx-phase-scan` | `links` plus an lpGBT EPRX phase-select scan on `--scan-selection` (default: `--selection`). The EPRX groups are switched to fixed phase (TRACKMODE 0) for the scan and restored afterwards. |
| `blnw` | Through the BL/NW baseline / noise-width scan (Step 7); stops after the figures. |
| `qinj` | Everything: thresholds, self-trigger, QInj preparation, **sends the injection burst**, reads the FIFO, saves results, then masks the links (Step 12). |
| `cosmics` | Like `qinj`, but the **QInj stage is skipped**: no injection (`QInjEn=0` on every pixel), BL/NW over all 256 pixels per chip (a new scan, or `--blnw-load`), thresholds `DAC = baseline + --offset` (pixels are configured with chip-wide broadcast writes; only `DAC` is written per pixel, then a few pixels are read back), self-trigger, then continuous acquisition for `--duration` seconds. Raw 32-bit FIFO words go to `results/cosmics/run_<NNNN>_<UTC time>/run_<NNNN>_file_<n>_PF.dat`, a new file every `--chunk-seconds`; `run_info.json` in the same folder records the configuration, file list and how the run ended. Ctrl+C stops cleanly. See section 8. |

## 3. Options

| Option | Default | Meaning |
|---|---|---|
| `--repo-root` | parent of `pathfinder/` | Repository root (where the tamalero drivers are found). |
| `--mapping` | `pathfinder_mapping.yaml` | Mapping file (absolute path, or name relative to `pathfinder/`). |
| `--selection` | `{"0":"all"}` | Daughters/hybrids to read out. JSON or shorthand: `0:1,2,3` (D0 H1-3), `0:1,2,3;2:all` (`;` or `/` separates boards), `2:all,3:all` (a comma before `N:` also starts a new board), `0` (D0, all hybrids), `all` (D0-D6, all hybrids). Also accepted by `--trigger-selection` and `--scan-selection`. |
| `--trigger-selection` | = selection | Daughters/hybrids that contribute to the trigger. Same format as `--selection` (`0:0` = D0H0); must be a subset of `--selection`, otherwise the script stops at Step 2.1. |
| `--trigger-logic` | `or` | Combine trigger inputs with `or` / `and`. |
| `--ip`, `--rb-id` | `192.168.0.10`, `0` | KCU IP address and readout-board id. |
| `--board-config` | `default` | Board configuration name. |
| `--rate` | `320` | ETROC link rate, 320 or 640 Mbps. Settings (phase select, trigger delay) are rate-specific. |
| `--softboot-retries` | 2 | After ETROC initialization (Step 5), ETROCs whose `controllerState` is not 11 (usually 7) get `softBoot` pulsed 1 then 0, up to N times, and the state is re-read. 0 disables. `disPowerSequence` is not changed. ETROCs that stay not ready only get a warning in Step 5.1; use `--drop-unlocked` to drop them at Step 6 if their link does not lock. |
| `--lock-retries [N]` | off (0) | Step 6: ETROCs with unlocked E-links are first diagnosed (`controllerState`, `pllUnlockCount`, `disScrambler`), get `softBoot` if `controllerState` is not 11, and automatic bit alignment is retried. Skipped by default; the bare flag retries once, `--lock-retries N` retries N times. Only after that are they scanned (`--no-lock-scan` to skip), dropped (`--drop-unlocked`) or the run stops. Automatic alignment runs on the selected links briefly, so already-locked links may re-align too. |
| `--no-lock-scan` | off | Step 6: by default, E-links still unlocked after recovery get an automatic EPRX phase scan (the EPRX groups are switched to fixed phase for the scan and restored). The scan prints the 5/5 lock window and a suggested phase per ETROC; nothing is applied. This option turns the scan off. |
| `--apply-phase` | off | Step 6: also apply the suggested phase (middle of the longest 5/5 lock run) to the scanned ETROCs, align once and recheck all links. The EPRX groups stay in fixed-phase mode, and the other E-links of those groups lose automatic tracking, so check their lock afterwards. |
| `--drop-unlocked` | off | In Step 6, ETROCs whose E-links are not locked are dropped from the run (selection, trigger sources, receiver masks) and the remaining ETROCs continue. Without it, an unlocked link stops the run. |
| `--skip-vtrx` | off | Hard-reset the VTRx+ (DAQ GPIO8) as usual but skip all VTRx+ I2C access, including its TX1/TX2 configuration in the optical-link step. The VTRx+ stays at its reset defaults, so check that READY=1 and FEC=0 still pass. |
| `--skip-high-power` | off | Skip setting and verifying ETROC high power mode (Step 5.2); the ETROCs keep their current power mode. |
| `--trigger-bits` | `1` | Merged trigger bits (0, 1, 2). Written to every selected ETROC (merge on, trigger granularity) and to the FPGA `TRIG_DATA_SIZE` in Step 5.3, and read back. |
| `--trigger-delay` | `469` | FPGA `TRIG_DLY_SEL` (one global delay line). |
| `--l1a-delay` | `501` | Pixel `L1Adelay` (BX) written to every selected ETROC. Different from the FPGA delay and from the FC input delay bits. |
| `--l1a-table` | none | Per-ETROC `L1Adelay` table from menu 17: a JSON path or `latest`. ETROCs not in the table use `--l1a-delay`. Applied in Step 8 (section 7.1). |
| `--scan-selection` | = selection | Subset to scan with `eprx-phase-scan`. |
| `--phase-settings` | `{}` | Fixed phases applied after initialization, e.g. `'{"D3H1":4}'`. Sets fixed phase mode for the affected groups (see section 7). |
| `--blnw` / `--pixels` | `sample` | BL/NW coverage: `sample` = 4 pixels/chip (corners), `all` = 256 pixels/chip, `etroc` = the 64 pixels that spell ETROC (rows 1–14); all other pixels get no baseline and stay off. `cosmics` always uses `all`. |
| `--blnw-load` | off | Load saved BL/NW instead of scanning: `latest` (newest completed result per chip in the database), a scan number (`42`) or tag (`20261213T153000Z`), or a `.pkl` path (section 5). |
| `--blnw-db` | `pathfinder/results/blnw/baseline_history.sqlite` | BL/NW history database. New scans are written to it (with a pickle backup in the same folder); `--blnw-load` reads it. |
| `--setup` | none | Setup file: board name per daughter card, hybrid name and HV per hybrid, temperature and note (section 5.1). Stored with every new BL/NW scan. |
| `--blnw-match` | `name` with `--setup`, else `slot` | How `--blnw-load` finds a chip's saved BL/NW: by hybrid name from `--setup`, or by slot (`D0H1`). |
| `--blnw-missing` | `scan` | `--blnw-load`, chips without a saved result: `scan` = scan only those chips; `stop` = stop at Step 7.1; `slot` = use the newest result of the same slot (may be another chip). |
| `--no-save` | off | Do not save the BL/NW pickle. |
| `--plot` (`--plots`) / `--no-plots` (`--no-plot`) | no plots | Show the BL/NW viewer (section 5.2) in the workflow (Step 7.2). Menu 14 always works. |
| `--offset` | `50` | Threshold DAC = baseline + offset. |
| `--qinj` / `--charge-fc` | `15` | Injected charge in fC (1..32). |
| `--qinj-cnt` / `--qinj-count` | `1` | Injection pulses per burst. |
| `--fifo-reads` | `3` | FIFO read passes after one burst (no extra injections). |
| `--empty-slot-bcid` | `500` | `emptySlotBCID` written to every ETROC for the QInj stage and the delay scans (menus 15, 17, 19, 22, 27); range 0..4095, read back and checked. A value above 3563 (the normal BCID range is 0..3563), e.g. 4095, disables the flashing trigger bit. Menu 26 changes it during the session. Cosmics runs do not write this register. |
| `--print-records` | off | `qinj` stage and menu 22: print the full header/data/trailer records grouped by E-link instead of the per-E-link count table. Without it only the count table is printed. Menu 19 always prints the count table. |
| `--duration` | `43200` | `cosmics` only: acquisition time in seconds (12 h). |
| `--note` | empty | Run note (free text). Stored with a new BL/NW scan (after the note of `--setup`), in the QInj JSON and in the cosmics `run_info.json`. HV and temperature go into `--setup`. |
| `--read-interval` | `0.1` | `cosmics` only: pause in seconds after each FIFO read. |
| `--chunk-seconds` | `300` | `cosmics` only: start a new data file every N seconds. |
| `--inject-count` | `0` | `cosmics` only: also send N single charge-injection pulses at random times within `--duration`, on the 4 corner pixels of every ETROC, charge `--charge-fc`. `0` = no injection. Times go to `injections.csv`. |
| `--inject-mode` | `random` | `cosmics` with `--inject-count`: `random` = random times on the 4 corner pixels; `pattern` = evenly spaced pulses (middle of each interval), each with a different 16×16 pixel pattern (the words CMS, ETL, ETROC, FNAL, SMU, then cross, X, diamond, ring, smiley; rows 0 and 15 stay off in ETROC and FNAL), repeated if N > 10. |
| `--scan-output` | (none) | Override folder for diagnostic JSON files. Default: `pathfinder/results/<kind>/`. |
| `--monitor-seconds` | `3` | Duration of the uplink monitor in the motherboard check. |
| `--wrap` | off | By default long output lines are not wrapped (cut at the terminal edge, so widen the window to see more); `--wrap` restores normal wrapping. Not applied when output is redirected. |
| `--interactive` | off | Open the diagnostic menu after a hardware stage (and at the end). |
| `--step` | off | Pause after every step with the menu, so you can debug and retry in the same session. |

BL/NW results are saved in the database `pathfinder/results/blnw/baseline_history.sqlite` and, as a backup for now, in `blnw_<timestamp>.pkl` in the same folder.

## 4. Workflow steps

| Step | Title | Action | What to check |
|---|---|---|---|
| 0 | Repository setup | Set repository paths and locate drivers. | Repository and driver paths must match this test installation. |
| 1 | Test parameters | Load control functions and apply command-line selections. | Review mapping, chip selection and connection parameters. |
| 2 | Wiring preview | Resolve selected ETROCs using the mapping YAML. | I2C routes and readout masks should match the connected hardware. |
| 2.1 | Trigger preview | Calculate the trigger mask without writing hardware. | Trigger sources must be included in the readout selection. |
| 3 | KCU connection | Connect to KCU and perform the register loopback test. | Loopback must pass. Initial optical status is not the final post-configuration result. |
| 4 | Motherboard initialization | Create rb, configure declared lpGBTs, configure TRIG clocks and enable the selected data links. | Both declared lpGBT objects must be available; ELINK_WIDTH must read back correctly. |
| 4.1 | Optical-link configuration and checks | Configure optical links (EPRX enable/invert, and EPRX phase tracking set to auto, `TRACKMODE=2`), verify readback and monitor uplinks, then check lpGBT status. | For Pathfinder, both READY flags must stay 1 and FEC counters stay 0 at the sampled times. |
| 5 | ETROC initialization | Create the selected ETROC objects. | Selected chips must be connected; motherboard-only runs stop before this step. |
| 5.1 | ETROC communication and register checks | Check I2C communication with the initialized chips, then read the key registers. | A failed I2C check names the ETROC and the error; register readings are printed per chip. |
| 5.2 | High power mode | Apply ETROC high power mode and verify it (skipped with `--skip-high-power`). | Power-mode readback must report high at the sampled pixel. |
| 5.3 | Link rate and merge configuration | Apply merged trigger data (ETROC and FPGA trigger bits) and the link rate. | Merge, TRIG_DATA_SIZE and rate readbacks must pass; subsequent link retries preserve these settings. |
| 6 | E-link lock check | Check selected E-link locks before pixel calibration. | On failure use compare, masks, phase scan/apply, then retry this check. |
| 6.1 | Link diagnostics | Read settings, masks, controllerState and lock status. | Check optical link, rate/merge, ENABLE/INVERT/TERM and masks before scanning phase. |
| 7 | BL/NW scan settings | Apply pixel coverage and BL/NW save options. | sample scans 4 pixels per chip; all scans 256 pixels per chip. |
| 7.1 | BL/NW scan | Load saved BL/NW per chip (`--blnw-load`) or scan; new scans are written to the BL/NW database. | Check the source table (which scan each chip comes from) and the progress bar; chips without saved data are scanned. |
| 7.2 | BL/NW figures | With `--plot`: open the BL/NW viewer (one window, one page per daughter card; section 5.2). | The script waits until the window is closed (q). |
| 8 | Pixel thresholds | Apply baseline-derived DAC thresholds and activate scanned pixels. | Threshold configuration must complete before acquisition. |
| 9 | Self-trigger configuration | Apply the selected trigger mask, combination logic and delay. | Inspect mask, lock and FC diagnostic output. |
| 10 | QInj preparation | Enable injection on calibrated pixels. | No automatic trigger/FC delay tuning is performed. |
| 11 | Data Acquisition | Use current prepared settings. | Errors return to debugging; retry resends an injection burst and resets FIFO. |
| 11.1 | FC input delay scan | Scan all four clk/data delay-bit combinations: 00, 01, 10, 11. | Original FC bits are restored, even on acquisition failure; other chips remain unchanged. |
| 12 | End of test | Mask the declared readout banks using the notebook cleanup step. | This does not power down chips or disable every external trigger source. |

### Run modes

The workflow always runs from Step 0 up to the end point given by `--stage` (section 2). It cannot start in the middle,
because each step needs the objects created by the earlier ones. `--step` and `--interactive` only change when it stops:

| Options | On success | On a failed step |
|---|---|---|
| neither | Runs straight through to the end of the stage, then exits. | Prints the error and traceback, then exits. Hardware settings already written stay in place. |
| `--interactive` | Runs straight through, then opens the menu at the end of the stage. | Opens the menu at the failed step. |
| `--step` | Pauses after every step with the menu (implies `--interactive`). | Opens the menu at the failed step. |

In the menu opened at a step: **r** reruns the step, **Enter/c** continues (only once the step passes), **0** exits. Exiting never powers down hardware.
The menu at the end of the stage has no r / Enter lines.

## 5. BL/NW history database

Every BL/NW scan is written to one SQLite file, `pathfinder/results/blnw/baseline_history.sqlite` (`--blnw-db` for another file), while it runs. Each scan has a number (`scan 42`, unique in this file) and a time tag (`20261213T153000Z`, unique on any machine); both are printed in Step 7.1. Tables:

| Table | One row per | Content |
|---|---|---|
| `scans` | scan | number, tag, start/end, status (`running`, `completed`, `failed`, `interrupted`), BL/NW mode, mapping, rate, power mode, KCU, git commit/branch, temperature, note, the setup file and its full text |
| `scan_chips` | chip of a scan | slot (`D0H1`), board, hybrid, HV, I2C route, E-links, `controllerState`, pixels OK/failed, BL/NW mean and std |
| `pixels` | pixel | slot, row, col, baseline, noise width, error, time |

Noise width 0 is a result and is stored as 0; a failed pixel has empty (NULL) baseline and noise width and an error text. Ctrl+C during a scan keeps the pixels measured so far and marks the scan `interrupted`. `--no-save` writes neither the database nor the pickle. For now a pickle backup (`blnw_<timestamp>.pkl`) is still written next to the database.

A full-matrix scan is slow. Later runs can load saved results:

```bash
python3 pathfinder/pathfinder_test.py --stage qinj --blnw all --setup setup.yaml --blnw-load latest ...
```

- `--blnw-load latest`: for **each chip** the newest **completed** result. Chips may come from different scans (e.g. one chip rescanned later). Running, failed and interrupted scans are never used.
- `--blnw-load 42` or `--blnw-load 20261213T153000Z`: only that scan. `--blnw-load file.pkl`: a pickle file, as before.
- Matching (`--blnw-match`): with `--setup` by **hybrid name**, so the baselines follow the chip when a hybrid is moved to another slot; a slot without a hybrid name in the setup file is matched by slot. Without `--setup` by slot, with a warning.
- A saved result must cover the requested `--blnw` pixels: a `sample` (4 pixel) result cannot serve `--blnw all`; an `all` result can serve `sample` or `etroc` (only the requested pixels are used).
- Chips without a usable result (`--blnw-missing`): `scan` (default) scans only those chips and saves them as a new scan; `stop` stops at Step 7.1; `slot` takes the newest result of the same slot (warning: may be another chip).
- Step 7.1 prints where every chip comes from before anything is used. Chips found by hybrid name in their own slot are summarized as one line per scan (consecutive slots joined, e.g. `D0H0..D3H3`); only the chips to look at get a row: moved, matched by slot, slot fallback, or missing (scanned now):

  ```
  Source                                Age       Chips
  scan 42 (20261213T101500Z)            3 h       22 chips: D0H0..D4H1, D5H0..D5H3
  scan 37 (20261209T154210Z)            4 days    1 chip: D4H3

  Chip    Hybrid      Source                              Age       Note
  D4H2    HYB-118     scan 42 (20261213T101500Z) D2H1     3 h       moved (was in D2H1)
  D6H0    -           scan 42 (20261213T101500Z)          3 h       no hybrid name: matched by slot
  D6H1    HYB-140     -> new scan                                   no completed result for hybrid HYB-140 covering 256 pixels

  [SUCCESS] Loaded 25 chips from the database, scanning 1
  ```

- The QInj JSON and the cosmics `run_info.json` record the source of every chip (`blnw_sources`), the setup and the run note.
- Pixels whose scan failed are skipped when thresholds are set.
- Baselines drift with temperature and supply. Rescan after changing the ETROC power supply or the conditions.

### 5.1. Setup file (`--setup`)

What is plugged in and the conditions the script cannot read. Board names are per daughter card, hybrid names and HV per hybrid; all fields are optional, other top-level keys are allowed and stored too.

```yaml
note: dark box closed
temperature_c: -25
daughters:
  D0:
    board: DC-07
    hybrids:
      H1: {name: HYB-112, hv_v: 150}
      H2: {name: HYB-087, hv_v: 150}
      H3: {name: HYB-120, hv_v: 0}     # bare chip, no sensor
```

Slots must exist in the mapping and a hybrid name may be used only once. Step 2 prints board, hybrid and HV of every selected slot (also in the offline preview), so the file can be checked without hardware.

### 5.2. BL/NW viewer (Step 7.2 / menu 14)

One window for all selected ETROCs. Each page is one daughter card: 2 rows x 4 columns, baseline on top, noise width below, columns H0..H3 in fixed order (a hybrid that is not selected shows `not selected`). With the Eliminator mapping (one hybrid per daughter card) the columns are the selected ETROCs, four per page.

| Key | Action |
|---|---|
| ← / → | previous / next daughter card |
| m | 2D maps |
| h | 1D histograms (only for `--blnw all` / `etroc`; `sample` has 4 pixels only) |
| Tab | switch maps / histograms |
| n | pixel numbers on the maps on/off (on by default) |
| q / Esc | close the window; the script continues |

With `--setup`, the page title shows the board name (`D0 (DC-07)`) and every panel the hybrid name (`HYB-112`) instead of the slot; a slot without a hybrid name in the setup file keeps its slot (`D0H3`). On an Eliminator page, where every hybrid is on its own card, the panels show board and hybrid (`EL-1 HYB-301`). Without `--setup` only the slots are shown. Every baseline map has its own colour scale (baselines differ between chips); noise width uses 0..15. Histograms: baseline 0..1024 in 128 bins of 8 DAC codes, noise width 0..15 in bins of 1. The window uses the mplhep CMS style (default matplotlib style if mplhep is missing). Only the pixels in use are shown (e.g. the 4 corners when a full scan is loaded with `--blnw sample`); failed pixels are white and are not counted in the histograms. Nothing is saved (use `plot_blnw.py`, section 5.3). Over SSH without a display the viewer prints a warning and the run continues.

### 5.3. BL/NW plots outside the DAQ (`plot_blnw.py`)

The same pages as the viewer, from the history database or a pickle backup, saved as files. No hardware and no `--setup` needed: board and hybrid names are stored with every scan.

```bash
python3 pathfinder/plot_blnw.py --list                  # newest 20 scans (--list N for more)
python3 pathfinder/plot_blnw.py                         # the newest scan
python3 pathfinder/plot_blnw.py 42                      # scan 42, or its tag 20261213T101500Z
python3 pathfinder/plot_blnw.py 42 --chips D0H1,D0H2    # only these slots
python3 pathfinder/plot_blnw.py results/blnw/blnw_20261213_101500_123456.pkl
python3 pathfinder/plot_blnw.py 42 --format pdf         # one PDF with all pages
python3 pathfinder/plot_blnw.py 42 --show               # the paging viewer instead of files
```

```
 scan  tag               status       mode    note                     chips
   42  20261213T101500Z  completed    all     dark box closed          D0H1=HYB-112 D0H2=HYB-087 D0H3=HYB-120
   41  20261213T094012Z  interrupted  all                              D0H1=HYB-112 D0H2=HYB-087 D0H3=HYB-120
```

| Option | Default | Meaning |
|---|---|---|
| `SOURCE` | `latest` | `latest` (newest scan), a scan number, a time tag, or a `.pkl` file |
| `--db` | `pathfinder/results/blnw/baseline_history.sqlite` | BL/NW history database |
| `-o DIR` | `plots/` next to the database | Output folder |
| `--format` | `png` | `png`: one file per page and view, `blnw_scan_0042_<tag>_D0_maps.png`, `..._D0_hists.png`; `pdf`: one file `blnw_scan_0042_<tag>.pdf` (maps pages, then histogram pages) |
| `--no-numbers` | numbers on | No pixel numbers on the maps |
| `--dpi` | 150 | PNG resolution |
| `--mapping` | stored with the scan | Mapping YAML for the page layout (Pathfinder or Eliminator) |
| `--show` | off | Open the viewer (needs a display) instead of saving |

- Interrupted and failed scans are plotted too (what was measured); the title says `INTERRUPTED` / `FAILED`. `--blnw-load` never uses them.
- Histograms only for `all` / `etroc` scans, as in the viewer. With `--chips` the file names get the slots (`..._D0H1-D0H2_D0_maps.png`).
- The footer of every page gives the database, scan, status, mode, start time and note.
- The database is opened read-only: the script never writes to it, so it is safe to run while the DAQ is scanning, and on a copy or a read-only file.

## 6. Interactive menu

`READ ONLY` = no hardware change; `WRITE HARDWARE` = changes registers/settings.

| # | Action | Kind | What it does | Prompts / notes |
|---|---|---|---|---|
| 0 | Exit | | Leave the menu; hardware is not powered down. | |
| 1 | KCU Status | READ ONLY | Read KCU status, clocks and available E-link lock flags. |  |
| 2 | Uplinks Status | READ ONLY | Read READY and FEC counters now and once per second for 10 seconds; counters are not reset. |  |
| 3 | Reset FEC Counters | WRITE HARDWARE | Clear historical FEC counts on both uplinks. |  |
| 4 | Configure Optical Links | WRITE HARDWARE | Apply the tested Pathfinder lpGBT/VTRx+ profile (including EPRX `TRACKMODE=2`), clear FEC counts and verify for 10 seconds. | Only for `pathfinder_mapping.yaml`. Replaces a fixed phase set by menu 13 / `--phase-settings`. |
| 5 | Read Receiver Masks | READ ONLY | Read DAQ/TRIG disable masks without changing them. |  |
| 6 | Enable Selected Readout Links | WRITE HARDWARE | Apply masks for initialized selected ETROCs; other receivers remain disabled. |  |
| 7 | Rerun Bitslip and Check Links | WRITE HARDWARE | Rerun shared bitslip; report selected link status. Does not change masks. | Shared bitslip may realign other channels. |
| 8 | Retry Direct I2C Reads | READ ONLY | Read mapped ETROC register 0 repeatedly, including chips not initialized yet. No reset/default configuration. | Prompts for an I2C selection JSON, e.g. `{"5":"all"}`, and the number of read repetitions (default 3). |
| 9 | Compare Links | READ ONLY | Compare initialized ETROCs side by side; no resets or configuration writes. | Prompts for ETROC IDs (Enter = all) and whether to show only differences. |
| 10 | Check Link Rate | READ ONLY | Compare configured FPGA/lpGBT/ETROC rates. |  |
| 11 | Set Link Rate | WRITE HARDWARE | Set FPGA, lpGBT receiver and ETROC link rate (320/640), then rerun bitslip. EPRX tracking mode is not changed here. Trigger delay may need to be found again. | Prompts for the link rate: 320 or 640. |
| 12 | Scan EPRX Phase Select | WRITE HARDWARE | Stop acquisition first. Scan selected D/H; restore phases, group modes and readout masks. Shared bitslip may realign other channels. | Prompts for ETROC IDs, e.g. `D3H1, D3H2` (Enter = all initialized). A selection JSON such as `{"3":[1]}` is still accepted. |
| 13 | Apply EPRX Phase Select | WRITE HARDWARE | Apply explicit phases to selected D/H and retain fixed group mode; restore readout masks afterwards. | Prompts for phases as JSON, e.g. `{"D3H1":4}` (phase 0..14). |
| 14 | Plot BL/NW Results | READ ONLY | Open the BL/NW viewer on the results in memory (section 5.2). Close the window (q) to return. | Needs BL/NW results in memory. |
| 15 | Scan Trigger Delay | WRITE HARDWARE | Requires prepared QInj. Scan FPGA delay with fixed pixel L1Adelay; restore FPGA delay and readout masks. |  |
| 16 | Set Trigger Delay | WRITE HARDWARE | Set and verify FPGA TRIG_DLY_SEL; pixel L1Adelay is unchanged. | Prompts for the FPGA delay (0..511). |
| 17 | Scan L1A Delay | WRITE HARDWARE | Requires prepared QInj. Like Scan Trigger Delay, but the FPGA `TRIG_DLY_SEL` stays unchanged and the pixel `L1Adelay` is scanned. One line per value (headers / data / trailers), then per ETROC the peak, the half-max window with its width, and the chosen `L1Adelay` (window centre). Previous values are restored afterwards. | Prompts for start/stop `L1Adelay` (default 491..511, inclusive), the ETROC IDs to scan (e.g. `D0H3` or `D0H1, D0H3`; Enter = all initialized) and whether to apply the table now. Only the chosen ETROCs are scanned and only their table entries are replaced; the others keep their `L1Adelay` and their receivers stay masked during the scan (QInj stays enabled on them, the injection is a broadcast). Uses `--qinj-cnt`. Saves `pathfinder/results/l1a_delay/l1a_delay_<time>.json`; see section 7.1. |
| 18 | Set L1A Delay | WRITE HARDWARE | Requires prepared QInj. Show the current pixel `L1Adelay` of every ETROC (marked `(table)` if it comes from the table), then set and verify it on explicit ETROCs; the values are kept for later scans. | Prompts for ETROC IDs (Enter = all initialized) and one `L1Adelay` (0..511). Applies to the scanned pixels. |
| 19 | Scan FC Input Delay | WRITE HARDWARE | Scan 00/01/10/11 on one initialized ETROC using QInj; restore original FC bits even on failure. | Prompts for the target ETROC, e.g. `D5H1`. |
| 20 | Set FC Input Delay | WRITE HARDWARE | Set and verify fcClkDelayEn/fcDataDelayEn on explicit targets; keep the requested settings. | Shows the current FC delay bits of all initialized ETROCs first, then prompts for ETROC IDs, e.g. `"D0H0", "D0H1"`, and one value: 00, 01 or 10; shows the table again afterwards. |
| 21 | Set QInj Charge and Threshold Offset | WRITE HARDWARE | Requires prepared QInj. Change the injected charge (QSel) and/or the threshold offset (DAC = baseline + offset) on the scanned pixels and read them back. No injection is sent. |
| 22 | Charge Injection Acquisition | WRITE HARDWARE | Reuse prepared thresholds/self-trigger. Use the current charge and offset (set them with menu 21) and the pulse count from the command line, acquire and save per-link records. | Uses `--qinj` / `--qinj-cnt` and the current emptySlotBCID; prompts for FIFO read passes. Prints the per-E-link count table, or the full records if the script was started with `--print-records`. |
| 23 | Read ADC Monitoring | READ ONLY | Configure mapped ADC channels, calibrate and read values. Missing daughter boards may show out-of-range readings. |  |
| 24 | Check ADC Against Internal References | READ ONLY | Per lpGBT, no external connections: calibration gain/offset, internal supply monitors, driver conversion error, and TRIG hardware-differential vs subtraction. VDDMONENA is switched briefly and restored. |  |
| 25 | Compare Pixel Settings and BL/NW | READ ONLY | Read back QInjEn/QSel/TDC/readout/DAC/L1Adelay of selected pixels (default: the BL/NW pixels, i.e. the four corners) and show the BL/NW baseline and noise width next to them. Rows that differ from the others or have no baseline are flagged. Use it to compare an ETROC with no data against a working one. |  |
| 26 | Set emptySlotBCID | WRITE HARDWARE | Requires prepared QInj. Write `emptySlotBCID` (0..4095) to all initialized ETROCs and read it back. The value is kept for menus 15, 17, 19, 22 and 27 until the script exits. Values above 3563 (e.g. 4095) disable the flashing trigger bit. | Prompts for the value (Enter = current). Does not change cosmics runs. |
| 27 | Send L1A and Read Back | WRITE HARDWARE | Requires prepared QInj. Send plain L1As from the FPGA (no charge injection; `TRIG_ENABLE_MASK` and the self-trigger are left as they are) and count the headers/trailers each ETROC returns. Shows whether the ETROC readout answers L1A, independent of the self-trigger path. | Prompts for the number of L1As (default 50) and FIFO read passes. Prints `E-link N (ETROC): X headers / X trailers for N L1As sent`; with `--print-records` also the records. Saves `interactive_l1a_<time>.json`. Compare the header count with the number sent, e.g. at emptySlotBCID 500 and 4095. |

Menus 15, 17, 18, 19, 21, 22, 26 and 27 appear only after QInj preparation (`--stage qinj`).
They enable the selected links temporarily, so they also work after Step 12 has masked the links. The temporary selection reruns bitslip only if the selected links are not already locked.

### 6.1. ADC check against internal references (menu 24)

No external connections and no daughter card needed; runs on both lpGBTs. It reports the stored vs freshly measured calibration (gain should be 1.65-2, offset about 512), the internal supply monitors (VDD, VDDTX, VDDRX, VDDA should read about 1.2 V; VDDIO depends on the board), the temperature-sensor channel in volts, and two checks of the conversion used by `read_adcs()`:

- The driver converts `calibrated code / 1023`. The lpGBT formula is `Vin = 0.5 + (code - offset) / (gain * 512)`. The report shows the difference between the two at several input voltages (it is zero at 0.5 V and grows towards 0 V and 1 V, tens of mV at the ends).
- The current channels are computed as the difference of two single-ended reads. On TRIG the report compares this with the hardware differential read of the same pin pair, and shows the `read_adcs/hardware` ratio.

Use these to decide whether the legacy `conv` factors should be corrected before checking the board channels. Results go to `pathfinder/results/adc/`.

## 7. Per-slot settings in `pathfinder_mapping.yaml`

EPRX phase mode: the lpGBT initialization (Step 4.1 / menu 4) sets every used EPRX group to automatic phase tracking
(`TRACKMODE=2`, continuous tracking). Nothing changes it afterwards, including a link-rate change.
Only a fixed phase (menu 13 or `--phase-settings`; menu 12 restores the previous mode after the scan) switches the affected groups to `TRACKMODE=0`.
`TRACKMODE` is shared by four EPRX inputs. To return to auto after a fixed phase, rerun menu 4 (or the script from the start).

Settings are rate- and slot-specific. At 640 Mbps expect to need a different `TRIG_DLY_SEL` (one global value for the whole board, found per setup) and per-hybrid lpGBT `PHASESELECT`;
320 Mbps worked with the defaults. A hybrid that needs the FC data delay (found on D2H0 at 640 Mbps) is listed in the mapping:

```yaml
fc_delay:
  clk_delay_enabled: ["D1H0"]           # fcClkDelayEn = 1
  data_delay_enabled: ["D0H0", "D2H0"]  # fcDataDelayEn = 1
```

Both keys are optional. An ETROC listed in either list gets both bits written during initialization:
each bit is 1 if the ETROC is in the matching list, 0 otherwise (so `D0H0` above gets clk=0, data=1; `D2H0` listed in both gets clk=1, data=1).
ETROCs in neither list are not touched. The bits only act in manual FC alignment mode (`fcSelfAlignEn=0`).
This needs the `configure_fc_delay` function in `pathfinder_control.py`.

### 7.1. Per-ETROC L1Adelay table

`TRIG_DLY_SEL` is one global FPGA value, so ETROCs whose trigger or FC path differs by a few BX need their own pixel `L1Adelay`.
The script finds and applies these values in three steps:

1. Set the global `--trigger-delay`, then run menu 17 (Scan L1A Delay). It keeps `TRIG_DLY_SEL` fixed, scans `L1Adelay`, prints one line per value, and then per ETROC the peak, the half-max window with its width, and the chosen value (window centre). The result is saved to `pathfinder/results/l1a_delay/l1a_delay_<time>.json` together with the `TRIG_DLY_SEL` it was built at.
2. Answer `y` to apply it right away, or leave it and apply later.
3. Start later runs with `--l1a-table <file>` (or `latest`): Step 8 writes each ETROC's value instead of `--l1a-delay`. A warning is printed if the table was built at a different `TRIG_DLY_SEL` than the current `--trigger-delay`. An ETROC without data in the scan is left out of the table.

The table depends on `TRIG_DLY_SEL` and on the link rate, so rescan after changing either. Menu 15 (Scan Trigger Delay) scans with the single `--l1a-delay` for all ETROCs and writes the table back afterwards.

**Compensation test (notebook section 11.6 only).** Checks whether `L1Adelay` really compensates a shifted `TRIG_DLY_SEL`. The current `TRIG_DLY_SEL` is the reference and must give data at `--l1a-delay`. For each offset (default `-6,-3,0,3,6`, must include 0) it sets `TRIG_DLY_SEL = reference + offset`, scans `L1Adelay` over `--l1a-delay` ± (largest offset + 8), and prints per ETROC how far the `L1Adelay` window centre moved relative to offset 0. If both delays act on the same timing, the shift equals the offset (slope close to 1). `TRIG_DLY_SEL` and the pixel `L1Adelay` are restored afterwards; the result is saved as `l1a_comp_<time>.json`. If a shifted window runs into the end of the scanned range, the centre is wrong; use smaller offsets.

## 8. Cosmic run (`--stage cosmics`)

Runs the normal start-up (init, links, BL/NW), configures all 256 pixels of every selected ETROC, turns on the self-trigger and reads the FIFO continuously. No charge injection. The raw 32-bit FIFO words are saved to disk; decoding is done offline.

**Before you start**

1. All ETROCs you want to measure lock and send data. Check with `--stage links` first (do not use `--drop-unlocked` for this, it hides the ETROCs that are missing).
2. Write down the conditions the script cannot read: sensor HV and temperature go into the `--setup` file (section 5.1), anything else (orientation, ...) into `--note`.
3. Know the trigger board: `--trigger-selection`, written like `--selection` (`0:0` = D0H0; default: the first selected ETROC).

**Short test run (always do this first)**

```bash
python pathfinder/pathfinder_test.py --stage cosmics --selection 0:all \
    --trigger-selection 0:0 --offset 50 --duration 120 --chunk-seconds 30 --note "dry run"
```

Check:

- Step 8: `broadcast configuration applied ... readback OK` for every ETROC (no `readback mismatch`).
- Step 9: `TRIG_ENABLE_MASK` is the board you expect.
- Step 10 says `SKIPPED (cosmics stage)`.
- Step 11: a status line every 10 s with `read_errors=0`, `backlog_rounds`, `fifo_full` and `lost_words`. The word count may stay low or 0 without sensors.
- At the end: `Cosmic run completed`, and the run folder has `run_<NNNN>_file_*_PF.dat` and `run_info.json`.

**Real run**

```bash
python pathfinder/pathfinder_test.py --stage cosmics --selection 0:all,1:all \
    --trigger-selection 0:0 --offset 50 --blnw-load latest \
    --duration 43200 --chunk-seconds 300 --note "HV 150 V, horizontal, lab"
```

- `--duration` is in seconds (43200 = 12 h). A new file is started every `--chunk-seconds`.
- `--blnw-load latest` reuses the last BL/NW scan (it must cover all 256 pixels); leave it out to scan again.
- Stop early with **Ctrl+C**: the files are closed and `run_info.json` says `stopped by user`.

**Where the data is**: `results/cosmics/run_<NNNN>_<UTC time>/`, e.g. `run_0008_20261213T101500Z/`

- Every cosmic run gets the next run number (4 digits), printed at the start of Step 11 (`Run 8: ...`). Failed and stopped runs keep their number, and a retry of Step 11 starts a new run.
- The last number is kept in `results/cosmics/last_run_number` (one number, plain text). The next run uses the larger of this number and the highest `run_<NNNN>_*` folder, plus 1, so moving run folders away never reuses a number. Do not lower it by hand. With `--scan-output` the counter is kept in that folder instead.

| File | Content |
|---|---|
| `run_<NNNN>_file_<n>_PF.dat` | raw 32-bit little-endian FIFO words, one file per `--chunk-seconds` (`PF` = Pathfinder; runs before the run numbers wrote `file_<n>_CE.dat`) |
| `run_info.json` | run number, note, ETROCs, trigger board and logic, offset, delays, rate, start/end time, words per file, `backlog_rounds`, how the run ended |

**During and after the run**

- Every 10 s: elapsed time, number of files, words read, read errors, `backlog_rounds`, `fifo_full`, `lost_words`.
- `[WARNING] FIFO not drained ...` means data arrive faster than they are read (for example a noisy ETROC or too low a threshold). The file rollover and the end time still work, but data can be lost (see `lost_words`). The plain `FIFO.read()` of tamalero loops until the FIFO is empty and would never return in this case, so the cosmic run reads for at most 1 s per round.
- Every 60 s a link check; `[WARNING] An E-link is not locked` means data may be missing (the run continues).
- 50 FIFO read errors in a row stop the run.
- Pixels with no baseline stay off. Count them as "not measured", not as disconnected. List ETROCs that are not measured (not locking) in `--note`.
- `status` in `run_info.json` should be `completed` (or `stopped by user`). Anything else, look at the terminal output.

**Mimic a cosmic run with charge injection (optional)**

```bash
python pathfinder/pathfinder_test.py --stage cosmics --selection 0:all --inject-count 50 --charge-fc 15 \
    --duration 600 --chunk-seconds 120 --note "injection test"
```

- `--inject-count N` sends N single pulses at random times (uniform within `--duration`) on the 4 corner pixels of every selected ETROC. The charge is fixed (`--charge-fc`); `QInjEn` is switched off again at the end.
- `injections.csv` in the run folder lists the scheduled and the actual send time of each pulse (seconds since the start of the acquisition). The send time is accurate to about the read interval (~0.1 s, up to 1 s when the FIFO is flooded). Compare it with the events in the `.dat` files to count what was lost.
- It tests the readout chain (self-trigger, FIFO, files, offline decoding). It does not test the bump bonds and does not give a random phase inside the 25 ns clock cycle.
- `--inject-mode pattern`: one pulse every `duration / N` seconds, each with its own pixel pattern, the same on every selected ETROC. Example for 10 minutes, one pulse per minute: `--duration 600 --inject-count 10 --inject-mode pattern --charge-fc 15` (pulses at 30 s, 90 s, ... 570 s). `QSel` is written to all pixels once; before every pulse `QInjEn` is switched to the new pattern with I2C writes (the larger patterns take longer; the time is printed and reading is paused meanwhile). `injections.csv` has the pattern name for each pulse.
- The ETROC pixel numbering starts at the bottom right: (row 0, col 0) is the bottom-right pixel, (15, 15) the top-left one. The patterns are drawn for this orientation, so the text reads correctly when the pixels are shown with (15, 15) at the top-left; the console prints them that way.
- The pixels without injection still self-trigger on noise, so hot pixels can still flood the FIFO.

Suggested procedure for the pattern test (use an ETROC without always-firing pixels, for example `--selection 0:1 --trigger-selection 0:1`):

1. Short check, about 2 minutes:

   ```bash
   python pathfinder/pathfinder_test.py --stage cosmics --selection 0:1 --trigger-selection 0:1 \
       --offset 50 --duration 120 --chunk-seconds 60 \
       --inject-count 2 --inject-mode pattern --charge-fc 15 --note "inject dry run"
   ```

   Check: Step 10 prints the pattern preview with (15, 15) at the top-left; Step 11 prints `Injection 1: CMS set in ...` and `Injection 2: ETL set in ...`, and at the end `Injections sent: 2 of 2`; `injection_errors=0`; the run folder has `injections.csv` and `run_info.json` contains an `injection` entry.

2. Ten-minute run, one pattern per minute:

   ```bash
   python pathfinder/pathfinder_test.py --stage cosmics --selection 0:1 --trigger-selection 0:1 \
       --offset 50 --duration 600 --chunk-seconds 60 \
       --inject-count 10 --inject-mode pattern --charge-fc 15 --note "inject patterns"
   ```

   The ten patterns are sent at 30 s, 90 s, ... 570 s.

3. Cosmics always scans all 256 pixels. `--blnw-load latest` skips the scan only if a saved `all` result exists; a file from `--blnw etroc` (64 pixels) is skipped automatically.
4. After the run, keep the terminal output, `injections.csv` and `run_info.json` together with the `.dat` files. Match each time in `injections.csv` to the events in the data to see whether the pattern appears and has the right orientation.

**Not covered**: no external trigger (the trigger comes from the ETROC pixels, self-trigger); no decoding or per-pixel hit counting (do that offline on the `.dat` files).

## 9. If something goes wrong

General: read the `[FAILED] <step>` line, fix the cause, press **r** to rerun the step.
Use `--step --interactive` to stay in one session. Partial hardware configuration may remain after a failure.
Power cycling the ETROC supply resets settings such as `fcDataDelayEn` to 0.

| Symptom | What to check / do |
|---|---|
| `InitializationError` during **FC termination** | The FC termination step needs all four ETROCs of a daughter card to answer on I2C. Check the others (menu 8). |
| I2C read of a hybrid fails (menu 8; register 0 should read `0x2C` = 44) | The four hybrids of a daughter share one I2C bus (addresses 0x60-0x63), so one bad chip can break the others. Check the ETROC power supply, reseat the daughter card, power cycle. |
| I2C read fails on a daughter card powered **separately** (not through the motherboard), e.g. D6 with a longer FFC | The I2C lines need pull-ups, and the pull-up resistors are on the motherboard. When the ETROC supply goes motherboard → FFC → daughter, the pull-ups are powered through that path and I2C works. When the supply goes straight to the daughter card, the motherboard pull-ups are not powered and I2C reads fail, even though the chip is fine and other slots work. Fix: provide the pull-up supply (tested and confirmed on D6); do not assume a bad chip or a longer FFC is the cause. |
| VTRx+ does not answer on I2C after power-up and only works after its reset pin is pulled low (seen on a new motherboard) | The VTRx+ RSTB pin (active low) is wired to DAQ lpGBT GPIO8. `ReadoutBoard.vtrx_hard_reset()` pulses GPIO8 low (0.2 s) and releases it when the `ReadoutBoard` is created, before the VTRx+ is initialized, so no setting is needed. It can also be called by hand to reset the VTRx+ again. |
| One hybrid does not lock at 640 Mbps (Step 6 / menu 9) | Rate-specific. Scan EPRX phase select (menu 12) and apply the result (menu 13 or `--phase-settings`); the lpGBT EQ setting (`EPRX{e}EQ`) can also help. EPRX termination is enabled in the lpGBT init. |
| Links lock but one chip is missing or has too few events | Read the per-E-link table. Event E-link number = 28 x bank + lpGBT E-link (TRIG E4/E6/E8/E10 = 32/34/36/38). No headers: link or trigger path. Headers present but the L1 counter is far below the pulse count: L1A/FC not received, try menu 19/20 (`fcDataDelayEn`). Wrong or empty BCID window: scan the trigger delay (menu 15/16), scan the per-ETROC L1Adelay (menu 17) or change `--l1a-delay`. |
| `invalidFCCount` constant but L1As are lost | It only counts malformed FC commands. Judge by the received L1A count and try the FC delay bits (menu 19/20). |
| `controllerState` is not 11 (`ETROC.is_good()` fails) | Check the ETROC supply. Seen once as 7 on one hybrid; cause not understood. |
| Trigger does not reach all chips | Trigger mask bit = 14 x bank + E-link/2; TRIG E4..E10 are bits 16-19 (`0xF0000`). Check `--trigger-selection`. |
| "Link lock lost during QInj preparation" | The script refuses to send the burst. Rerun bitslip (menu 7), check links (menu 9), then retry (r). |
| `--blnw-load`: a chip shows `-> new scan` or the run stops (`--blnw-missing stop`) | No completed result in the database for that hybrid name (or slot) that covers the requested pixels: never scanned, only a `sample` scan while `all` is requested, or the scan was interrupted. Check the hybrid name in `--setup`. With `--blnw-load file.pkl`: the file is incomplete or lacks one of the selected ETROCs. |
| Cosmic run writes only `file_0`, stays at 0 bytes and does not end | Older versions called `FIFO.read()`, which never returns while data keep arriving. Use the current script: it reads for at most 1 s per round and prints `FIFO not drained`. If that warning appears, find which ETROC/pixel triggers continuously (raise `--offset`, select one ETROC) and check `lost_words`. |
| KCU does not answer / uhal errors | Check `--ip` (default 192.168.0.10), power and the Ethernet link. |
| Start over | Press r for the failed step. For a clean start rerun the script from the beginning (exiting does not reset the hardware). |

## 10. Notes

- Menu 22 and the `qinj` stage print the full header/data/trailer records per E-link (the notebook-style output) when the script is started with `--print-records`; otherwise they print the per-E-link count table.
- Nothing touches hardware unless `--stage` is `motherboard` or later.
- Output files: BL/NW database and pickle backups in `pathfinder/results/blnw/`, diagnostic JSON files in `pathfinder/results/trigger_delay/`, `qinj/`, `fc_delay/`, `phase_scan/` (or `--scan-output` if given).

# Agenium Export — Synchronized Power & Inference Benchmark

This package measures **throughput**, **latency**, and **average power** of hls4ml
neural-network overlays running on a **Xilinx ZCU102** board, and produces a
single reproducible summary table.

---

## 1. Hardware & image

| Item | Value |
|------|-------|
| Board | Xilinx **ZCU102** (Zynq UltraScale+ MPSoC) |
| SD-card image | **`ZCU102-2.6.0.img`** — download from CERNBox: <https://cernbox.cern.ch/s/Ou7XFnLST5STpg3> |
| Python | 3.x (provided by the PYNQ image) |

### Flashing the board

1. Write `ZCU102-2.6.0.img` to a microSD card (≥ 16 GB):

```bash
# Linux/macOS — replace /dev/sdX with your SD card device
sudo dd if=ZCU102-2.6.0.img of=/dev/sdX bs=4M conv=fsync status=progress
```

   On Windows you can use [balenaEtcher](https://etcher.balena.io/) or Win32DiskImager.

2. Set the ZCU102 boot mode switches to **SD boot**, insert the card, and power on.
3. Connect over Ethernet/USB-serial and log in (default PYNQ credentials:
   user `xilinx`, password `xilinx`).

The PYNQ framework (`pynq`, overlay drivers, `numpy`) is **preinstalled** on this
image — you do not need to install it yourself.

---

## 2. Files in this package

| File | Role |
|------|------|
| `pynq_deployment.py` | Loads the overlay, runs throughput + latency benchmarks, writes markers/results, and launches the power monitor only during throughput. |
| `overlay_driver.py` | `NeuralNetworkOverlay` — DMA send/receive wrapper around the bitstream. |
| `power_monitor_og.c` | Reads the board INA power rails and logs `PS / PL / MGT / Total` power **with a `CLOCK_MONOTONIC` timestamp** per sample. |
| `power_log_io.py` | Loader for power logs (handles legacy 4-column and new 5-column timestamped format). |
| `analyze_synced_power.py` | Aligns inference markers to power samples and reports the average power per inference. Optional diagnostic plot. |
| `summarize_benchmark_table.py` | Builds the final summary table across all configs. |
| `plot_power_logs.py` | Standalone power-log plotter. |
| `run_deployment.sh` | Runs **one** configuration end-to-end. |
| `run_all_deployments.sh` | Runs **all three** configurations + the summary table. |
| `requirements.txt` | Python dependencies. |
| `*.bit` / `*.hwh` | Overlay bitstreams and metadata. **Not included in this repository** — download from CERNBox (see below). |
| `power_logs/` | Output directory (logs, markers, results JSON, plots, summary). |

### Bitstream and hardware description files

The `.bit` and `.hwh` files are not stored in this repository due to their size (~25 MB each).
Download them from CERNBox:

**<https://cernbox.cern.ch/s/9U8hrXsTSWkbX4I>**

Place all downloaded `.bit` and `.hwh` files **at the same level as this README** (i.e. directly inside `agenium-export/`). The scripts expect them there and will fail with `Bitstream not found` if they are missing or placed in a subdirectory.

---

## 3. Setup (on the board)

```bash
cd agenium-export

# 1. (Optional) install/verify Python deps — pynq is already on the image
python3 -m pip install -r requirements.txt

# 2. Compile the power monitor
gcc -Wall -o power_monitor_og power_monitor_og.c
```

> The power monitor reads the board's hwmon/INA sysfs nodes, so it must run on
> the ZCU102 itself (typically as `root` / via `sudo`).

---

## 4. Reproduce all results (one command)

```bash
./run_all_deployments.sh
```

This runs the three benchmark configurations in sequence and then prints and
saves the summary table.

| Config name | Bitstream | Frequency | Image |
|-------------|-----------|-----------|-------|
| `50k_4b_256_dim256_freq200` | `50k_4b_256.bit` | 200 MHz | 256×256 |
| `100k_4b_256_dim256_freq300` | `100k_4b_256.bit` | 300 MHz | 256×256 |
| `100k_4b_dim512_freq250` | `100k_4bit.bit` | 250 MHz | 512×512 |

All configs use fixed `--input_number_of_channels 3 --output_number_of_channels 2`.

Outputs land in `power_logs/`:

```
power_logs/
├── <config>.txt              # raw power samples + monotonic timestamps
├── <config>.markers.csv      # per-inference start/end timestamps
├── <config>.results.json     # throughput_fps, latency_ms, metadata
├── <config>_synced.png       # 3 consecutive inference windows (green=included)
└── benchmark_summary.txt      # final table
```

---

## 5. Run a single configuration

```bash
./run_deployment.sh -o power_logs/run.txt -m 50k_4b_256.bit -f 200 -d 256
```

| Flag | Meaning |
|------|---------|
| `-o` | Power-log output path (`.txt`) |
| `-m` | Bitstream (`.bit`; a matching `.hwh` must sit beside it) |
| `-f` | PL clock frequency in MHz |
| `-d` | Square image dimension |
| `-i` | Inference iterations (optional, default 200) |

The power monitor runs **only during the throughput loop**; the latency
benchmark is measured separately with no power sampling.

---

## 6. Re-run the analysis only (no board needed)

If you already have the logs in `power_logs/`, you can regenerate the table and
plots on any machine with `numpy` + `matplotlib`:

```bash
# Single log: average power + diagnostic plot
python3 analyze_synced_power.py --plot power_logs/50k_4b_256_dim256_freq200.txt

# Full summary table across all configs
python3 summarize_benchmark_table.py --power-dir power_logs --plot
```

---

## 7. The summary table

`summarize_benchmark_table.py` writes `power_logs/benchmark_summary.txt`:

| Column | Definition |
|--------|------------|
| Model | Configuration label |
| Deployment | Toolflow (`hls4ml`) |
| Frames s⁻¹ | Throughput (`throughput_fps`) |
| Power (W) | Average PS+PL power over all inference windows |
| Latency (ms) | Single-frame latency |
| Pixels s⁻¹ W⁻¹ (×10⁶) | `frames_per_s × image_dim² / power_w / 1e6` |

Example (current logs):

```
Model                            | Deployment   | Frames s⁻¹     | Power (W)    | Latency (ms)   | Pixels s⁻¹ W⁻¹ (×10⁶)
---------------------------------+--------------+----------------+--------------+----------------+-----------------------
50k – 4bit – 256x256 (f=200)     | hls4ml       | 1070.5         | 3.7          | 2.0            | 19.2
100k – 4bit – 256x256 (f=300)    | hls4ml       | 1494.4         | 3.7          | 1.6            | 26.8
100k – 4bit – 512x512 (f=250)    | hls4ml       | 305.2          | 4.0          | 5.7            | 20.1
```

---

## 8. How synchronization works

1. `power_monitor_og` logs each sample as
   `PS, PL, MGT, Total, t_mono_ns` using `clock_gettime(CLOCK_MONOTONIC, …)`.
2. `pynq_deployment.py` records a `start` / `end` marker per inference using
   Python's `time.perf_counter_ns()` (same monotonic source).
3. `analyze_synced_power.py` maps each marker window onto the power samples that
   fall inside it and reports the pooled mean power — the green regions in the
   `_synced.png` plots are the samples actually included.

---

## 9. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `./power_monitor_og not found or not executable` | Run the `gcc` build step in section 3. |
| `Bitstream not found` / overlay load fails | Ensure both `<model>.bit` **and** `<model>.hwh` exist in this folder. |
| Permission denied reading power rails | Run as `root` / with `sudo` on the board. |
| `Import "pynq" could not be resolved` (in an editor) | Expected off-board; `pynq` only resolves on the ZCU102 image. |

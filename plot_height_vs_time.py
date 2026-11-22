"""Height-vs-time graphs for Strauss_Space flight-recorder CSVs.

Run:  .venv/bin/python plot_height_vs_time.py
For every "Saturn V - <payload> t payload (<note>).csv" in
"CSV data/Saturn 5 data/Flight data" it writes "<same name without .csv> -
height vs time.png" to "CSV data/Saturn 5 data/Height vs time (each flight)"
(named after the CSV, so two flights with the same payload get separate
graphs). The all-flights-on-one-graph version is drawn by
flight_efficiency.py.

How it works:
  * Reading: the recorder writes one row every 3 s (2 s in older files) with
    columns height (m) ... time (s) ..., and leaves 3 empty lines whenever a
    stage separates. The file is read line by line: a run of empty lines
    after data means "a new stage starts with the next row", so the time of
    that next row is remembered as a staging time; every other line is split
    on commas and its height and time are kept.
  * Drawing: one line, height in km against time in minutes. Each staging
    time gets a thin dotted vertical line labelled with the stage that lit
    (Saturn V order: S-II, then S-IVB). The highest point is marked and
    labelled with its height. If the last row is far below the highest
    point, the flight came back down (did not reach orbit) and that is noted
    in the title.
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SATURN = HERE / "CSV data" / "Saturn 5 data"
DATA = SATURN / "Flight data"
OUT = SATURN / "Height vs time (each flight)"
STAGES_AFTER_FIRST = ["S-II", "S-IVB"]     # Saturn V upper stages, in lighting order

# Colours (reference data-viz palette, light theme).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
LINE = "#2a78d6"                           # series blue


def read_flight(path):
    """Returns (times_s, heights_m, staging_times_s).

    Walks the file: the first line is the header (its column names give the
    positions of 'height' and 'time'); a blank line sets a flag; the first
    data line after blank lines records its time as a staging time."""
    times, heights, staging = [], [], []
    lines = path.read_text().splitlines()
    header = lines[0].split(",")
    hi, ti = header.index("height"), header.index("time")
    gap = False
    for line in lines[1:]:
        if not line.strip():
            gap = True
            continue
        cols = line.split(",")
        t, h = float(cols[ti]), float(cols[hi])
        if gap and times:
            staging.append(t)
        gap = False
        times.append(t)
        heights.append(h)
    return times, heights, staging


def plot(path):
    payload = re.search(r"([\d.]+) t payload", path.name).group(1)
    times, heights, staging = read_flight(path)
    minutes = [t / 60 for t in times]
    km = [h / 1000 for h in heights]

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Recessive frame: light grid behind, no top/right spines, muted ticks.
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)

    ax.plot(minutes, km, color=LINE, linewidth=2, solid_capstyle="round")

    # Staging: dotted line at each stage's ignition, labelled near the top.
    top = max(km)
    for i, t in enumerate(staging):
        name = STAGES_AFTER_FIRST[i] if i < len(STAGES_AFTER_FIRST) else f"stage {i + 2}"
        ax.axvline(t / 60, color=INK_2, linewidth=1, linestyle=":")
        ax.text(t / 60, top * 1.04, f" {name}", color=INK_2, fontsize=9, va="bottom", ha="left")

    # Highest point: a marker with a ring of the surface colour, and its height.
    peak = km.index(top)
    ax.plot(minutes[peak], top, "o", markersize=8, color=LINE, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    ax.annotate(f"highest {top:,.0f} km", (minutes[peak], top), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=9, color=INK)

    fell_back = km[-1] < 0.5 * top
    title = f"Saturn V, {payload} t payload: height vs time"
    if fell_back:
        title += " (did not reach orbit)"
    # The note in the file name's brackets (when it was recorded, "fixed
    # clock") goes on a smaller second line, so flights can be told apart.
    note = re.search(r"\((.*)\)", path.name)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=24)
    if note:
        ax.text(0, 1.025, "recorded " + note.group(1), transform=ax.transAxes, color=INK_2, fontsize=9, ha="left", va="bottom")
    ax.set_xlabel("Time since liftoff (minutes)", color=INK_2, fontsize=10)
    ax.set_ylabel("Height (km)", color=INK_2, fontsize=10)
    ax.set_xlim(0, minutes[-1])
    ax.set_ylim(0, top * 1.12)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{path.stem} - height vs time.png"
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out.name)


if __name__ == "__main__":
    for csv in sorted(DATA.glob("Saturn V - * t payload*.csv")):
        plot(csv)

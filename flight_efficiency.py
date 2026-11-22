"""Flight-efficiency analysis of Saturn V flights from the flight-recorder CSVs.

Run:  .venv/bin/python flight_efficiency.py
Reads every "Saturn V - <payload> t payload (...).csv" in
"CSV data/Saturn 5 data/Flight data" and writes the graphs to
"CSV data/Saturn 5 data/Flight efficiency".

What is computed and how (the CSV has no thrust and no velocity direction,
so both are rebuilt from what it does record):
  * Thrust acceleration a_T. The recorder writes G-force - the felt
    acceleration (thrust + drag)/m in g. Thrust points roughly along the
    velocity and drag against it, so G*g0 = (T - D)/m, hence
    a_T = T/m = G*g0 + D/m. On rails (time warp) and while coasting G = 0
    and D = 0, so a_T = 0 - engines off.
  * Ideal Δv (rocket equation, no losses) = integral of a_T over time
    (trapezoid rule over the CSV rows, 3 s apart). That is the speed the
    propellant would give in empty space with no gravity.
  * Flight-path angle γ: sin γ = (dh/dt) / v, with dh/dt from the central
    difference of neighbouring rows' heights. (The tilt column is the
    rocket's axis, not its velocity, so losses use γ.)
  * Gravity loss = integral of g*sin γ while the engines burn,
    g = GM/(R+h)². The share of thrust spent holding up against gravity.
  * Drag loss = integral of D/m while the engines burn.
  * Steering loss = integral of a_T*(1 - cos α) while the engines burn,
    α = angle of attack = tilt - (90° - γ): the angle between the rocket's
    axis (= thrust) and its velocity, both measured from the vertical. Only
    the a_T*cos α share of thrust pushes along the velocity; the rest turns
    the velocity instead of speeding it up.
  * The rest = ideal Δv minus all three losses: the speed the rocket
    actually gained, plus Earth's rotation (the CSV speed is relative to
    the surface) and the error of these estimates.
  * Specific orbital energy = v²/2 - GM/r (J/kg): kinetic plus potential
    energy per kilogram. It counts height and speed together, so it shows
    how much "orbit" each tonne of propellant bought even while the rocket
    trades speed for height on a coast.
"""
from pathlib import Path
import math
import re

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
SATURN = HERE / "CSV data" / "Saturn 5 data"
DATA = SATURN / "Flight data"
OUT = SATURN / "Flight efficiency"

G0 = 9.80665
GM = 6.674e-11 * 5.9722e24                 # as in PlanetBody: G * Earth's mass
R = 6_378_100.0                            # Earth's radius in the game, m
OMEGA = 7.2921e-5                          # Earth's rotation rate, rad/s
POWERED = 0.5                              # a_T above this (m/s²) = engines burning

# Colours: reference data-viz palette, light theme. Each payload keeps a
# fixed categorical slot (0 t blue, 50 orange, 100 aqua, 140 yellow) on
# every graph.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def read(path):
    """List of row dicts; blank lines in the CSV (stage separation) set
    the 'staged' flag on the next data row."""
    lines = path.read_text().splitlines()
    names = lines[0].split(",")
    rows, gap = [], False
    for line in lines[1:]:
        if not line.strip():
            gap = True
            continue
        row = dict(zip(names, map(float, line.split(","))))
        row["staged"] = gap and bool(rows)
        gap = False
        rows.append(row)
    return rows


def analyse(path):
    """Adds the running totals (see the module description) to every row
    and returns (payload in t, rows, 'reached orbit' flag)."""
    rows = read(path)
    payload = float(re.search(r"([\d.]+) t payload", path.name).group(1))
    # Propellant burned, as a running total. The fuel column jumps at
    # staging (it is counted afresh for the new set of tanks), so "start
    # minus now" does not work. Instead only the drops in fuel between
    # neighbouring rows of the same stage are summed; an interval across a
    # separation (staged flag) and any increase are skipped.
    burned = 0.0
    for i, r in enumerate(rows):
        if i and not r["staged"]:
            burned += max(0.0, rows[i - 1]["fuel"] - r["fuel"])
        r["burned_t"] = burned / 1000
    for i, r in enumerate(rows):
        m = r["mass"]
        # The recorder's velocity is relative to the rotating Earth, so the
        # felt acceleration picks up the Coriolis term 2Ωv (~0.11 g in orbit
        # even with the engines off). It is nearly perpendicular to thrust,
        # so the magnitudes add like the sides of a right triangle: the
        # thrust part = sqrt((G g0)² - (2Ωv)²).
        felt = math.sqrt(max(0.0, (r["G-force"] * G0) ** 2 - (2 * OMEGA * r["velocity"]) ** 2))
        r["a_T"] = felt + r["drag"] / m if felt > 0 else 0.0
        # dh/dt by central difference (one-sided at the ends).
        a, b = rows[max(i - 1, 0)], rows[min(i + 1, len(rows) - 1)]
        dt = b["time"] - a["time"]
        vz = (b["height"] - a["height"]) / dt if dt > 0 else 0.0
        r["sin_gamma"] = max(-1.0, min(1.0, vz / r["velocity"])) if r["velocity"] > 1 else 1.0
        r["g"] = GM / (R + r["height"]) ** 2
        # Angle of attack: rocket axis from vertical (tilt) minus velocity
        # from vertical (90° - γ). Negative = nose above the velocity.
        r["aoa"] = r["tilt"] - (90 - math.degrees(math.asin(r["sin_gamma"])))
        r["energy_MJ"] = (r["velocity"] ** 2 / 2 - GM / (R + r["height"])) / 1e6
    # Trapezoid-rule integrals: each interval adds the mean of the
    # integrand at its two ends times the interval's length.
    ideal = grav = drag = steer = 0.0
    for i, r in enumerate(rows):
        if i:
            p = rows[i - 1]
            dt = r["time"] - p["time"]
            on = lambda x: x["a_T"] > POWERED
            ideal += 0.5 * (p["a_T"] + r["a_T"]) * dt
            grav += 0.5 * ((p["g"] * p["sin_gamma"] if on(p) else 0) + (r["g"] * r["sin_gamma"] if on(r) else 0)) * dt
            drag += 0.5 * ((p["drag"] / p["mass"] if on(p) else 0) + (r["drag"] / r["mass"] if on(r) else 0)) * dt
            cosine = lambda x: x["a_T"] * (1 - math.cos(math.radians(x["aoa"]))) if on(x) else 0
            steer += 0.5 * (cosine(p) + cosine(r)) * dt
        r["dv_ideal"], r["loss_grav"], r["loss_drag"], r["loss_steer"] = ideal, grav, drag, steer
    # End of ascent: the first burn after which the engines stay off for
    # more than 60 s (staging pauses are shorter). After that - transfer.
    end, last_on = rows[-1]["time"], None
    for r in rows:
        if r["a_T"] > POWERED:
            last_on = r["time"]
        elif last_on is not None and r["time"] - last_on > 60:
            end = last_on
            break
    for r in rows:
        r["ascent"] = r["time"] <= end
        r["tw"] = r["a_T"] / r["g"]           # thrust-to-weight: thrust / weight
    top = max(r["height"] for r in rows)
    reached = rows[-1]["height"] > 0.5 * top
    return payload, rows, reached


def load():
    """All flights sorted by payload, each paired with its fixed colour:
    [(colour, (payload, rows, reached)), ...]."""
    flights = sorted((analyse(p) for p in DATA.glob("Saturn V - * t payload*.csv")), key=lambda f: f[0])
    return [(SLOTS[i % len(SLOTS)], f) for i, f in enumerate(flights)]


def style(ax):
    """Recessive frame: light grid behind, no top or right spines."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def figure(title, subtitle, n=1, width=10):
    fig, axes = plt.subplots(1, n, figsize=(width, 5.6), dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        style(ax)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, y=0.985)
    fig.text(0.01, 0.925, subtitle, ha="left", color=INK_2, fontsize=9)
    return fig, axes[0]


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT / name, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", name)


def label(payload, reached):
    return f"{payload:.0f} t" + ("" if reached else " (did not reach orbit)")


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, title="Payload", title_fontsize=9, alignment="left", **kw)


def lines(ax, flights, x, y, xs=1.0, ys=1.0, until=None):
    """One line per flight, coloured by its payload slot (named in the
    legend). until=None - ascent only (the ascent flag), else everything
    up to that time."""
    for color, (payload, rows, reached) in flights:
        pts = [(r[x] * xs, r[y] * ys) for r in rows if (r["ascent"] if until is None else r["time"] <= until)]
        ax.plot(*zip(*pts), color=color, linewidth=2, label=label(payload, reached), solid_capstyle="round")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    flights = load()

    # Time window for the time-axis graphs: the last row with the engines
    # burning in the first 20 minutes, over all flights (after that comes
    # the separate transfer to 1,000 km).
    ascent_end = max(max((r["time"] for r in rows if r["a_T"] > POWERED and r["time"] < 1200), default=0)
                     for _, (_, rows, _) in flights)
    window = ascent_end + 30

    for _, (payload, rows, reached) in flights:
        e = rows[-1]
        print(f"{payload:5.0f} t: ideal Δv {e['dv_ideal']:6.0f}, gravity loss {e['loss_grav']:5.0f}, steering {e['loss_steer']:5.0f}, "
              f"drag {e['loss_drag']:4.0f}, burned {e['burned_t']:7.1f} t, left {e['fuel']/1000:6.1f} t, orbit: {reached}")

    # 1. Speed vs propellant burned: what each tonne of propellant buys.
    fig, (ax,) = figure("Speed vs propellant burned",
                        "ascent to parking orbit; a steeper curve means more speed per tonne")
    lines(ax, flights, "burned_t", "velocity")
    ax.set_xlabel("Propellant burned (t)", color=INK_2)
    ax.set_ylabel("Speed relative to the surface (m/s)", color=INK_2)
    legend(ax)
    save(fig, "Speed vs propellant burned.png")

    # 2. Δv budget: where the propellant went (stacked horizontal bars,
    # 2 px surface-coloured gap between segments).
    parts = [("Gravity loss", "loss_grav", "#eb6834"),
             ("Drag loss", "loss_drag", "#e87ba4"),
             ("Steering loss", "loss_steer", "#6250d6"),
             ("Speed gained and other", None, "#2a78d6")]
    fig, (ax,) = figure("Δv budget: where the propellant went",
                        "whole flight; ideal Δv = ∫ thrust/mass dt, losses counted while the engines burn")
    ys = list(range(len(flights)))
    for y, (_, (payload, rows, reached)) in zip(ys, flights):
        e = rows[-1]
        left = 0.0
        for name, key, color in parts:
            w = e[key] if key else e["dv_ideal"] - e["loss_grav"] - e["loss_drag"] - e["loss_steer"]
            ax.barh(y, w, left=left, color=color, edgecolor=SURFACE, linewidth=2, height=0.6,
                    label=name if y == 0 else None)
            if w > 600:
                ax.text(left + w / 2, y, f"{w:,.0f}", ha="center", va="center", fontsize=8, color="white")
            left += w
        ax.text(left, y, f"  {left:,.0f} m/s", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [label(p, r) for _, (p, _, r) in flights], color=INK_2)
    ax.invert_yaxis()
    ax.set_xlabel("Δv (m/s)", color=INK_2)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right", ncols=4, bbox_to_anchor=(1, 1.0))
    ax.set_xlim(0, max(f[1][-1]["dv_ideal"] for _, f in flights) * 1.15)
    save(fig, "Delta-v budget.png")

    # 3. Losses building up over time: when exactly they are paid.
    fig, (a1, a2, a3) = figure("When the losses build up", f"ascent, first {window/60:.0f} min", n=3, width=15)
    lines(a1, flights, "time", "loss_grav", xs=1 / 60, until=window)
    lines(a2, flights, "time", "loss_steer", xs=1 / 60, until=window)
    lines(a3, flights, "time", "loss_drag", xs=1 / 60, until=window)
    a1.set_title("Gravity loss", loc="left", color=INK, fontsize=10)
    a2.set_title("Steering loss", loc="left", color=INK, fontsize=10)
    a3.set_title("Drag loss", loc="left", color=INK, fontsize=10)
    for ax in (a1, a2, a3):
        ax.set_xlabel("Time since liftoff (min)", color=INK_2)
        ax.set_ylabel("Accumulated (m/s)", color=INK_2)
    legend(a1)
    save(fig, "Losses over time.png")

    # 4. Thrust-to-weight - the lower it is, the longer the rocket "hangs"
    # against gravity and the bigger the gravity loss.
    fig, (ax,) = figure("Thrust-to-weight during ascent",
                        "thrust / weight at the current height; below 1 the rocket is held up by its horizontal speed")
    lines(ax, flights, "time", "tw", xs=1 / 60, until=window)
    ax.axhline(1, color=INK_2, linewidth=1, linestyle=":")
    ax.text(0, 1, " thrust = weight", color=INK_2, fontsize=8, va="bottom")
    ax.set_xlabel("Time since liftoff (min)", color=INK_2)
    ax.set_ylabel("Thrust / weight", color=INK_2)
    legend(ax)
    save(fig, "Thrust-to-weight.png")

    # 5. Trajectory in speed-height axes: how quickly the rocket leaves the
    # thick air and how much horizontal speed it builds.
    fig, (ax,) = figure("Height vs speed", "ascent to parking orbit")
    lines(ax, flights, "velocity", "height", ys=1 / 1000)
    ax.set_xlabel("Speed relative to the surface (m/s)", color=INK_2)
    ax.set_ylabel("Height (km)", color=INK_2)
    legend(ax)
    save(fig, "Height vs speed.png")


    # 6. Height over the whole flight, all payloads on one graph.
    fig, (ax,) = figure("Height vs time", "whole flight: ascent to a 200 km parking orbit, then the transfer up to 1,000 km")
    for color, (payload, rows, reached) in flights:
        ax.plot([r["time"] / 60 for r in rows], [r["height"] / 1000 for r in rows], color=color, linewidth=2,
                label=label(payload, reached), solid_capstyle="round")
    ax.set_xlabel("Time since liftoff (min)", color=INK_2)
    ax.set_ylabel("Height (km)", color=INK_2)
    ax.set_xlim(0)
    ax.set_ylim(0)
    legend(ax)
    save(fig, "Height vs time.png")

    # 7. Angle of attack: how far the thrust points away from the velocity.
    # Every degree costs a_T*(1 - cos α) of speed (the steering loss).
    fig, (ax,) = figure("Angle between thrust and velocity",
                        "ascent while the engines burn; negative = nose above the velocity (thrusting partly upward)")
    for color, (payload, rows, reached) in flights:
        pts = [(r["time"] / 60, r["aoa"]) for r in rows if r["ascent"] and r["a_T"] > POWERED]
        ax.plot(*zip(*pts), color=color, linewidth=2, label=label(payload, reached))
    ax.axhline(0, color=INK_2, linewidth=1, linestyle=":")
    ax.set_xlabel("Time since liftoff (min)", color=INK_2)
    ax.set_ylabel("Angle of attack (°)", color=INK_2)
    legend(ax)
    save(fig, "Angle of attack.png")

    # 8. Orbital energy per kg vs propellant burned: height and speed in one
    # number, so it is fair to compare even while a rocket trades one for
    # the other. Whole flight, including the transfer to 1,000 km.
    fig, (ax,) = figure("Orbital energy vs propellant burned",
                        "whole flight; specific orbital energy = v²/2 - GM/r (speed relative to the surface)")
    for color, (payload, rows, reached) in flights:
        ax.plot([r["burned_t"] for r in rows], [r["energy_MJ"] for r in rows], color=color, linewidth=2,
                label=label(payload, reached))
    circ = -GM / (2 * (R + 200e3)) / 1e6
    ax.axhline(circ, color=INK_2, linewidth=1, linestyle=":")
    ax.text(0, circ, " 200 km circular orbit", color=INK_2, fontsize=8, va="bottom")
    ax.set_xlabel("Propellant burned (t)", color=INK_2)
    ax.set_ylabel("Specific orbital energy (MJ/kg)", color=INK_2)
    legend(ax)
    save(fig, "Orbital energy vs propellant burned.png")

    # 9. The payload trade-off: propellant still in the tanks at the end
    # of the flight, against the payload carried.
    fig, (ax,) = figure("Propellant left vs payload",
                        "at the end of each flight (1,000 km orbit); the flight that ran dry did not reach orbit")
    for color, (payload, rows, reached) in flights:
        left = rows[-1]["fuel"] / 1000
        ax.plot(payload, left, "o", markersize=9, color=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3,
                label=label(payload, reached))
        ax.annotate(f"{left:,.1f} t", (payload, left), textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9, color=INK)
    ax.plot([f[0] for _, f in flights], [f[1][-1]["fuel"] / 1000 for _, f in flights], color=INK_2, linewidth=1,
            linestyle=":", zorder=1)
    ax.set_xlabel("Payload (t)", color=INK_2)
    ax.set_ylabel("Propellant left (t)", color=INK_2)
    ax.set_ylim(0, max(f[1][-1]["fuel"] for _, f in flights) / 1000 * 1.2)
    legend(ax)
    save(fig, "Propellant left vs payload.png")

    # 10. Mass over time: the stack getting lighter, the steps are stages
    # dropping. How fast the mass falls is what raises thrust-to-weight.
    fig, (ax,) = figure("Vehicle mass vs time", f"ascent, first {window/60:.0f} min; each step down is a stage dropped")
    lines(ax, flights, "time", "mass", xs=1 / 60, ys=1 / 1000, until=window)
    ax.set_xlabel("Time since liftoff (min)", color=INK_2)
    ax.set_ylabel("Mass (t)", color=INK_2)
    # Log scale: equal steps mean equal mass ratios, and the mass ratio is
    # what the rocket equation turns into speed. Ticks written as plain tonnes.
    ax.set_yscale("log")
    ax.set_yticks([100, 200, 300, 500, 1000, 2000, 3000])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    legend(ax)
    save(fig, "Vehicle mass vs time.png")

    # 11. Drag by height: where the air costs most (max drag around max-Q).
    fig, (ax,) = figure("Drag force vs height", "ascent through the atmosphere, first 80 km")
    for color, (payload, rows, reached) in flights:
        pts = [(r["drag"] / 1000, r["height"] / 1000) for r in rows if r["ascent"] and r["height"] < 80e3]
        ax.plot(*zip(*pts), color=color, linewidth=2, label=label(payload, reached))
    ax.set_xlabel("Drag (kN)", color=INK_2)
    ax.set_ylabel("Height (km)", color=INK_2)
    legend(ax)
    save(fig, "Drag vs height.png")


if __name__ == "__main__":
    main()

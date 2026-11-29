"""Flight-efficiency analysis of rocket flights from the flight-recorder CSVs.

Run:  .venv/bin/python flight_efficiency.py
For every rocket in ROCKETS it reads each "<rocket> - <payload> t payload
(...).csv" in "CSV data/<folder>/Flight data" and writes the graphs to
"CSV data/<folder>/Flight efficiency", every flight of that rocket on the
same graphs so the payloads can be compared.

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
  * Specific impulse Isp = T / (ṁ g0) (s): how much thrust each kg/s of
    propellant gives - the engine's own efficiency. ṁ is the drop in fuel
    per second from the neighbouring rows (rows where the flow changes -
    an engine cutting off, staging - are skipped), and T = a_T*m. As a
    check, the Saturn V's J-2 upper stages come out at 421 s - the game's
    exact value - in every flight.
  * Propulsive efficiency η = 2(v/c) / (1 + (v/c)²), c = Isp*g0 the
    exhaust speed: the share of the exhaust jet's energy that ends up in
    the rocket rather than left behind in the exhaust. It is 100 % only
    when the rocket moves exactly as fast as its exhaust (then the
    exhaust is left at rest); a slow rocket wastes most of it.
  * Graph lines are broken (not joined) across gaps of more than 5 s in
    the data - warp jumps - so no straight segment is drawn where nothing
    was recorded.
"""
from pathlib import Path
import math
import re

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
# One entry per rocket: its folder under "CSV data", the name its CSVs
# start with, and its first stage (name, engines, their vacuum Isp from
# EnginePerformance.cs) for the specific-impulse graph.
ROCKETS = [
    dict(folder="Saturn 5 data", name="Saturn V", first="S-IC (F-1 engines)", vacuum_isp=304.8, engine="F-1"),
    dict(folder="Starship data", name="Starship", first="Super Heavy (Raptor 2 engines)", vacuum_isp=347.0, engine="Raptor 2"),
    dict(folder="Falcon Heavy data", name="Falcon Heavy", first="Three cores (27 Merlin 1D)", vacuum_isp=311.0, engine="Merlin 1D"),
    # Atlas V 431 and Vulcan: the first stage's Isp here mixes the liquid
    # engine with the solid boosters (both burn from the recorded fuel).
    dict(folder="Atlas V 431 data", name="Atlas V 431", first="Booster (RD-180) + 3 solids", vacuum_isp=339.0, engine="RD-180"),
    dict(folder="Vulcan Centaur data", name="Vulcan Centaur", first="Booster (2 BE-4) + 2 solids", vacuum_isp=340.0, engine="BE-4"),
    dict(folder="Delta IV Heavy data", name="Delta IV Heavy", first="Three cores (RS-68A)", vacuum_isp=412.0, engine="RS-68A"),
    dict(folder="Long March 8A data", name="Long March 8A", first="Core + boosters (YF-100)", vacuum_isp=335.0, engine="YF-100"),
    dict(folder="Electron data", name="Electron", first="First stage (9 Rutherford)", vacuum_isp=333.0, engine="Rutherford"),
    dict(folder="Saturn IB data", name="Saturn IB", first="S-IB (8 H-1 engines)", vacuum_isp=296.0, engine="H-1"),
    dict(folder="Falcon 9 data", name="Falcon 9", first="Booster (9 Merlin 1D)", vacuum_isp=311.0, engine="Merlin 1D"),
    dict(folder="Vostok data", name="Vostok", first="Core + 4 strap-ons (RD-107/108)", vacuum_isp=313.0, engine="RD-107"),
    # Shuttle, SLS and Ariane 5: the first-stage Isp mixes the liquid core
    # with the solid boosters (both burn from the recorded fuel).
    dict(folder="Space Shuttle data", name="Space Shuttle", first="SRBs + External Tank (RS-25)", vacuum_isp=452.0, engine="RS-25"),
    dict(folder="SLS Block 1 data", name="SLS Block 1", first="Core stage (RS-25) + 2 solids", vacuum_isp=452.0, engine="RS-25"),
    dict(folder="Ariane 5 ECA data", name="Ariane 5 ECA", first="EPC (Vulcain 2) + 2 solids", vacuum_isp=431.0, engine="Vulcain 2"),
    dict(folder="Atlas V 401 data", name="Atlas V 401", first="Common Core Booster (RD-180)", vacuum_isp=339.0, engine="RD-180"),
]
# Set by run() for the rocket being drawn.
ROCKET = ROCKETS[0]
DATA = OUT = None

G0 = 9.80665
GM = 6.674e-11 * 5.9722e24                 # as in PlanetBody: G * Earth's mass
R = 6_378_100.0                            # Earth's radius in the game, m
OMEGA = 7.2921e-5                          # Earth's rotation rate, rad/s
LATITUDE = math.radians(-3.2)              # launch site (PlanetScene: Rocket.launchLatitudeDegrees)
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
    rows, gap, stage = [], False, 0
    # Stage number: counted from the mass, not the blank lines - the
    # recorder writes the blank lines a row or two after the stage has
    # actually gone, while the mass drops (by more than 5 %, far more than
    # one 3 s step of burning) in the very row it separates.
    for line in lines[1:]:
        if not line.strip():
            gap = True
            continue
        row = dict(zip(names, map(float, line.split(","))))
        row["staged"] = gap and bool(rows)
        stage += bool(rows) and row["mass"] < 0.95 * rows[-1]["mass"]
        row["stage"] = stage                 # 0 = first stage, 1 = second, ...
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
        # dh/dt by central difference (one-sided at the ends).
        a, b = rows[max(i - 1, 0)], rows[min(i + 1, len(rows) - 1)]
        dt = b["time"] - a["time"]
        vz = (b["height"] - a["height"]) / dt if dt > 0 else 0.0
        r["sin_gamma"] = max(-1.0, min(1.0, vz / r["velocity"])) if r["velocity"] > 1 else 1.0
        r["a_T"] = thrust_acceleration(r) if r["G-force"] > 0 else 0.0
        r["g"] = GM / (R + r["height"]) ** 2
        # Angle of attack: rocket axis from vertical (tilt) minus velocity
        # from vertical (90° - γ). Negative = nose above the velocity.
        r["aoa"] = r["tilt"] - (90 - math.degrees(math.asin(r["sin_gamma"])))
        r["energy_MJ"] = (r["velocity"] ** 2 / 2 - GM / (R + r["height"])) / 1e6
    # Propellant flow and specific impulse. ṁ comes from the two one-sided
    # fuel drops around each row and is kept only where both sides agree
    # within 3 % (a steady burn: no engine cutting off, no staging between).
    # Isp = a_T*m / (ṁ g0). In the air it rises with height as the air
    # pressure on the nozzles falls; in vacuum it is the engine's constant.
    for i, r in enumerate(rows):
        r["isp"] = r["eta"] = None
        if 0 < i < len(rows) - 1 and r["a_T"] > POWERED:
            a, b = rows[i - 1], rows[i + 1]
            d1, d2 = r["time"] - a["time"], b["time"] - r["time"]
            if r["staged"] or b["staged"] or not (0 < d1 < 5 and 0 < d2 < 5):
                continue
            f1, f2 = (a["fuel"] - r["fuel"]) / d1, (r["fuel"] - b["fuel"]) / d2
            if not (f1 > 0 and f2 > 0 and abs(f1 - f2) < 0.03 * max(f1, f2)):
                continue
            mdot = (f1 + f2) / 2
            r["isp"] = r["a_T"] * r["mass"] / (mdot * G0)
            # Propulsive efficiency with the exhaust speed c = Isp*g0.
            k = r["velocity"] / (r["isp"] * G0)
            r["eta"] = 100 * 2 * k / (1 + k * k)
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
    # Reached orbit: every flight here targets a 1,000 km orbit, so it made
    # it if it ended above 500 km and near its highest point. (A flight that
    # ran out of propellant can stop recording while still climbing to a
    # ~200 km peak - ending near its top - so the height floor matters.)
    top = max(r["height"] for r in rows)
    reached = rows[-1]["height"] > max(0.9 * top, 500_000)
    return payload, rows, reached


def thrust_acceleration(r):
    """Thrust per unit mass (m/s²) from the recorded G-force.

    The recorder measures acceleration relative to the rotating Earth, so
    its felt acceleration is the thrust and drag plus the two fictitious
    terms of a rotating frame:
        felt = a_T·n + drag + (-2Ω×v) + (-Ω×(Ω×r)).
    Everything but a_T is known, in local east / north / up axes:
      * n, the thrust direction = the rocket's axis: the flights go due
        east (the autopilot's ChoosePlane), so n = (sin tilt, 0, cos tilt).
      * drag = D/m against the velocity v = v(cos γ, 0, sin γ).
      * Ω = Ω(0, cos φ, sin φ) at the launch latitude φ; -2Ω×v is then
        2Ω(-cos φ·v_up, -sin φ·v_east, cos φ·v_east) - mostly straight
        up (~0.11 g in orbit) - and the centrifugal term is Ω²r cos²φ up.
    Calling the known part B: |a_T·n + B| = G·g0, a quadratic in a_T,
        a_T² + 2 a_T (n·B) + |B|² - (G g0)² = 0,
    whose positive root is a_T = -(n·B) + sqrt((n·B)² - |B|² + (G g0)²).
    (An earlier version assumed B ⟂ n; with the nose well above the
    velocity that overstated thrust by up to 15 %.)"""
    v, cg = r["velocity"], math.sqrt(max(0.0, 1 - r["sin_gamma"] ** 2))
    ve, vu = v * cg, v * r["sin_gamma"]
    d = r["drag"] / r["mass"]
    cphi, sphi = math.cos(LATITUDE), math.sin(LATITUDE)
    bx = -2 * OMEGA * cphi * vu - d * cg
    by = -2 * OMEGA * sphi * ve
    bz = 2 * OMEGA * cphi * ve + OMEGA ** 2 * (R + r["height"]) * cphi ** 2 - d * r["sin_gamma"]
    t = math.radians(r["tilt"])
    nb = bx * math.sin(t) + bz * math.cos(t)
    disc = nb * nb - (bx * bx + by * by + bz * bz) + (r["G-force"] * G0) ** 2
    return max(0.0, -nb + math.sqrt(max(0.0, disc)))


def load():
    """All flights sorted by payload, each paired with its fixed colour:
    [(colour, (payload, rows, reached)), ...]."""
    flights = sorted((analyse(p) for p in DATA.glob(f"{ROCKET['name']} - * t payload*.csv")), key=lambda f: f[0])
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
    fig.suptitle(f"{ROCKET['name']}: {title}", x=0.01, ha="left", color=INK, fontsize=13, y=0.985)
    fig.text(0.01, 0.925, subtitle, ha="left", color=INK_2, fontsize=9)
    return fig, axes[0]


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT / name, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", name)


def label(payload, reached):
    """'50 t', '21.3 t', '0.1 t' - rounded to 0.1 t, with no trailing '.0'
    (the :g format drops it), so small payloads (Electron's) still show."""
    return f"{round(payload, 1):g} t" + ("" if reached else " (missed the 1,000 km orbit)")


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, title="Payload", title_fontsize=9, alignment="left", **kw)


# US Standard Atmosphere 1976, exactly as the game's StandardAtmosphere.cs
# (same layers and constants), for the air density - the CSV doesn't record
# it. Per layer: base geopotential height (km), base temperature (K), lapse
# rate (K/km), base pressure (Pa).
ATM_BASE_KM = [0, 11, 20, 32, 47, 51, 71, 84.852]
ATM_BASE_K = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946]
ATM_LAPSE = [-6.5, 0, 1.0, 2.8, 0, -2.8, -2.0, 0]
ATM_BASE_PA = [101325, 22632.06, 5474.889, 868.0187, 110.9063, 66.93887, 3.956420, 0.3733836]


def air_density(altitude_m):
    """Air density (kg/m³) at an altitude. How, as in the game: the
    geopotential height h = r0·z/(r0 + z) (gravity weakens with height);
    the layer it falls in; temperature T = base + lapse × height into the
    layer; pressure from hydrostatic balance - exponential in a layer of
    constant temperature, a power law where it changes; then the ideal gas
    law ρ = p / (R·T), R = 287.053 J/(kg·K)."""
    km = max(0.0, altitude_m) / 1000
    h = 6356.766 * km / (6356.766 + km)
    layer = max(i for i, b in enumerate(ATM_BASE_KM) if h >= b)
    dh = h - ATM_BASE_KM[layer]
    t = ATM_BASE_K[layer] + ATM_LAPSE[layer] * dh
    if ATM_LAPSE[layer] == 0:
        p = ATM_BASE_PA[layer] * math.exp(-34.163195 * dh / ATM_BASE_K[layer])
    else:
        p = ATM_BASE_PA[layer] * (ATM_BASE_K[layer] / t) ** (34.163195 / ATM_LAPSE[layer])
    return p / (287.053 * t)


def climb(rows, top_m):
    """The rows of the climb up to 'top_m' metres, stopping where a flight
    falls back (50 km below its highest point so far - a parking orbit's
    own ~10 km dip between its low and high points mustn't stop it), so a
    failed flight's descent isn't drawn back across an altitude graph."""
    keep, top = [], 0.0
    for r in rows:
        if r["height"] > top_m or r["height"] < top - 50_000:
            break
        top = max(top, r["height"]); keep.append(r)
    return keep


def altitude_ticks(ax, top_km=100):
    """Altitude markers: labelled (with a grid line) every 10 km and a small
    unlabelled tick every 5 km for an axis up to ~150 km; every 50 km and
    10 km for a longer one (1,000 km - 10 km labels would be 100 of them).
    matplotlib's automatic choice was every 20 km. MultipleLocator puts a
    tick at every multiple of its step; the minor ones get no label."""
    major, minor = (10, 5) if top_km <= 150 else (50, 10)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(major))
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(minor))
    ax.tick_params(axis="x", which="minor", colors=INK_2, length=3)


def lines(ax, flights, x, y, xs=1.0, ys=1.0, until=None):
    """One line per flight, coloured by its payload slot (named in the
    legend). until=None - ascent only (the ascent flag), else everything
    up to that time."""
    for color, (payload, rows, reached) in flights:
        keep = [r for r in rows if (r["ascent"] if until is None else r["time"] <= until) and r[y] is not None]
        xs_, ys_ = broken(keep, lambda r: r[x] * xs, lambda r: r[y] * ys)
        ax.plot(xs_, ys_, color=color, linewidth=2, label=label(payload, reached), solid_capstyle="round")


def broken(rows, fx, fy, gap=5.0):
    """x and y lists for plotting, with a NaN inserted wherever two kept
    rows are more than 'gap' seconds apart. Matplotlib does not draw a
    segment to or from a NaN, so the line stops at the last recorded point
    and starts again at the next one instead of bridging the gap."""
    xs, ys = [], []
    for i, r in enumerate(rows):
        if i and r["time"] - rows[i - 1]["time"] > gap:
            xs.append(math.nan)
            ys.append(math.nan)
        xs.append(fx(r))
        ys.append(fy(r))
    return xs, ys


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
        print(f"{payload:7.1f} t: ideal Δv {e['dv_ideal']:6.0f}, gravity loss {e['loss_grav']:5.0f}, steering {e['loss_steer']:5.0f}, "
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

    # 7. Angle of attack: how far the thrust points away from the velocity.
    # Every degree costs a_T*(1 - cos α) of speed (the steering loss).
    fig, (ax,) = figure("Angle between thrust and velocity",
                        "ascent while the engines burn; negative = nose above the velocity (thrusting partly upward)")
    for color, (payload, rows, reached) in flights:
        keep = [r for r in rows if r["ascent"] and r["a_T"] > POWERED]
        ax.plot(*broken(keep, lambda r: r["time"] / 60, lambda r: r["aoa"]), color=color, linewidth=2,
                label=label(payload, reached))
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
        ax.plot(*broken(rows, lambda r: r["burned_t"], lambda r: r["energy_MJ"]), color=color, linewidth=2,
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
                        "at the end of each flight (1,000 km orbit); flights that missed it are labelled")
    for color, (payload, rows, reached) in flights:
        left = rows[-1]["fuel"] / 1000
        ax.plot(payload, left, "o", markersize=9, color=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3,
                label=label(payload, reached))
        ax.annotate(f"{left:,.{2 if left < 10 else 1}f} t", (payload, left), textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9, color=INK)
    ax.plot([f[0] for _, f in flights], [f[1][-1]["fuel"] / 1000 for _, f in flights], color=INK_2, linewidth=1,
            linestyle=":", zorder=1)
    ax.set_xlabel("Payload (t)", color=INK_2)
    ax.set_ylabel("Propellant left (t)", color=INK_2)
    # (A floor of 0.01 t keeps the axis valid if every flight ran dry.)
    ax.set_ylim(0, max(max(f[1][-1]["fuel"] for _, f in flights) / 1000 * 1.2, .01))
    legend(ax)
    save(fig, "Propellant left vs payload.png")


    # Engine efficiency in the air: the first stage's specific impulse by
    # height. At the pad the air pushes back on the nozzle exit and steals
    # thrust; the higher the rocket, the closer it gets to the vacuum value.
    # (The upper stages fly in vacuum at their engines' fixed value.) The
    # engine does not care about payload, so the lines lie on top of each other.
    fig, (ax,) = figure("First-stage specific impulse vs height",
                        f"{ROCKET['first']}, steady burn; how efficient the engines are as the air thins")
    for color, (payload, rows, reached) in flights:
        keep = [r for r in rows if r["isp"] is not None and r["stage"] == 0]
        # Drop the few rows next to the centre-engine cut-off, where the
        # attitude snaps and the thrust estimate jumps (more than 1 s off
        # the median of their neighbours), then break the line there.
        keep = [r for i, r in enumerate(keep)
                if abs(r["isp"] - sorted(x["isp"] for x in keep[max(0, i - 3):i + 4])[len(keep[max(0, i - 3):i + 4]) // 2]) < 1]
        ax.plot(*broken(keep, lambda r: r["height"] / 1000, lambda r: r["isp"]), color=color, linewidth=2,
                label=label(payload, reached))
    vac = ROCKET["vacuum_isp"]
    ax.axhline(vac, color=INK_2, linewidth=1, linestyle=":")
    ax.text(0, vac, f" {ROCKET['engine']} vacuum value, {vac} s", color=INK_2, fontsize=8, va="bottom")
    ax.set_xlabel("Height (km)", color=INK_2)
    ax.set_ylabel("Specific impulse (s)", color=INK_2)
    legend(ax, loc="lower right")
    save(fig, "First-stage specific impulse.png")

    # Propulsive efficiency: how much of the exhaust's energy the rocket
    # keeps. Low at liftoff (the rocket is slow, the exhaust carries the
    # energy away), climbing as the speed approaches the exhaust speed.
    fig, (ax,) = figure("Propulsive efficiency",
                        "ascent, steady burns only; share of the exhaust jet's energy that goes into the rocket")
    lines(ax, flights, "time", "eta", xs=1 / 60, until=window)
    ax.set_xlabel("Time since liftoff (min)", color=INK_2)
    ax.set_ylabel("Propulsive efficiency (%)", color=INK_2)
    ax.set_ylim(0, 105)
    legend(ax)
    save(fig, "Propulsive efficiency.png")

    # Payload fraction: payload as a share of the liftoff mass - the
    # headline efficiency number of a launcher.
    fig, (ax,) = figure("Payload fraction",
                        "payload / liftoff mass; hatched = missed the 1,000 km orbit")
    for i, (color, (payload, rows, reached)) in enumerate(flights):
        frac = 100 * payload * 1000 / rows[0]["mass"]
        ax.bar(i, frac, color=color, width=0.6, edgecolor=SURFACE, linewidth=2, hatch=None if reached else "//")
        ax.text(i, frac, f"{frac:.1f} %", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(flights)), [label(p, r) for _, (p, _, r) in flights], color=INK_2)
    ax.set_ylabel("Payload fraction (% of liftoff mass)", color=INK_2)
    ax.grid(axis="x", visible=False)
    save(fig, "Payload fraction.png")


    # Drag against altitude: where in the climb the air pushes back
    # hardest. Drag is ½ρv²·Cd·A: low down the air is thick but the rocket
    # slow, high up it's fast but the air thin, so each line bulges to a
    # peak in between (max drag, close to max-Q). Altitude across, drag up
    # the side, so the peak stands up as a hump. The ascent
    # only, up to 100 km (above that there's next to no air); a ring marks
    # each flight's peak. Lines break at data gaps (broken()).
    fig, (ax,) = figure("Drag vs altitude",
                        "ascent through the atmosphere; the ring marks each flight's peak drag")
    for color, (payload, rows, reached) in flights:
        keep = [r for r in rows if r["ascent"] and r["height"] <= 100_000]
        if not keep:
            continue
        ax.plot(*broken(keep, lambda r: r["height"] / 1000, lambda r: r["drag"] / 1000), color=color, linewidth=2,
                label=label(payload, reached), solid_capstyle="round")
        top = max(keep, key=lambda r: r["drag"])
        ax.plot(top["height"] / 1000, top["drag"] / 1000, "o", markersize=8, color=color,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    ax.set_xlabel("Altitude (km)", color=INK_2)
    ax.set_ylabel("Drag (kN)", color=INK_2)
    ax.set_xlim(0, 100)
    altitude_ticks(ax)
    ax.set_ylim(0)
    legend(ax, loc="upper right")
    save(fig, "Drag vs altitude.png")


    # Speed against height: the flight path in the two numbers that make an
    # orbit, height across and speed up the side. The climb runs up and to
    # the right as the rocket gains both;
    # a good ascent turns sideways early enough to build orbital speed
    # (~7.4 km/s relative to the surface here) without lingering low in the
    # thick air. After the parking orbit the transfer coast to 1,000 km
    # runs to the right and DOWN: the rocket trades speed for height on the
    # way up (energy is conserved on a coast), then the circularising burn
    # at the top adds a little back. Whole flight; lines break at data gaps
    # (broken()), so a warp jump isn't drawn as a straight line.
    fig, (ax,) = figure("Height vs speed",
                        "whole flight: the climb to the parking orbit, then the coast and burns up to 1,000 km; speed relative to the surface")
    for color, (payload, rows, reached) in flights:
        # A lost vehicle's last row is written with speed 0 where it was
        # destroyed; leave that out, or the line would jump back to 0 km/s.
        keep = [r for r in rows if r["velocity"] > 0 or r["time"] == 0]
        ax.plot(*broken(keep, lambda r: r["height"] / 1000, lambda r: r["velocity"] / 1000), color=color, linewidth=2,
                label=label(payload, reached), solid_capstyle="round")
    ax.set_xlabel("Height (km)", color=INK_2)
    ax.set_ylabel("Speed relative to the surface (km/s)", color=INK_2)
    ax.set_xlim(0)
    ax.set_ylim(0)
    legend(ax, loc="lower right")
    save(fig, "Height vs speed.png")


    # Drag loss, moment by moment: how fast the air is taking speed away at
    # each altitude - the drag deceleration D/m (m/s each second), counted
    # while the engines burn, as in the drag-loss total (module
    # description). It rises from zero at the pad (no speed yet), peaks low
    # in the climb where speed and thick air together are worst, and falls
    # back to zero above ~60 km where there's almost no air. The area under
    # each curve over time is that flight's total drag loss, given in the
    # legend. Note D/m, not drag D: a heavy rocket feels the same force as
    # a smaller deceleration, so this is what the drag costs in speed. The
    # whole climb to the 1,000 km orbit (flat zero above ~90 km - no air),
    # cut where a flight
    # falls back (50 km below its highest point so far - a parking orbit's
    # own ~10 km dip mustn't cut it), so a failed flight's descent isn't
    # drawn back across the graph. Lines break at data gaps (broken()).
    fig, (ax,) = figure("Drag loss vs altitude",
                        "how fast the air takes speed away at each altitude, while the engines burn; the legend gives each flight's total")
    for color, (payload, rows, reached) in flights:
        keep = climb(rows, 1_010_000)
        if not keep:
            continue
        rate = lambda r: r["drag"] / r["mass"] if r["a_T"] > POWERED else 0.0
        ax.plot(*broken(keep, lambda r: r["height"] / 1000, rate), color=color, linewidth=2,
                label=f"{label(payload, reached)}: {keep[-1]['loss_drag']:.0f} m/s in total", solid_capstyle="round")
    ax.set_xlabel("Altitude (km)", color=INK_2)
    ax.set_ylabel("Drag loss rate (m/s each second)", color=INK_2)
    ax.set_xlim(0, 1000)
    altitude_ticks(ax, 1000)
    ax.set_ylim(0)
    legend(ax, loc="upper right")
    save(fig, "Drag loss.png")

    # Companions to the drag-loss graph, on the same 0-1,000 km axis (named
    # so they sort next to it): drag = ½ × air density × speed² × Cd × area,
    # and these are the two things that change with altitude.
    #  * Air density: the same for every flight (it depends only on the
    #    height), so one line. It falls EXPONENTIALLY - by the same fraction
    #    for every km climbed, roughly halving every 5.5 km low down
    #    (ρ ≈ 1.225·e^(-h/8 km)) - drawn on an ordinary linear axis so the
    #    curve's real shape shows: a steep drop near the ground levelling
    #    off toward zero, never quite reaching it. Over 0-1,000 km that drop
    #    is squeezed into the first ~40 km, so an inset zooms in on 0-100 km.
    #    The values are the game's model (US Standard Atmosphere 1976 to
    #    86 km, the same steady thinning above).
    fig, (ax,) = figure("Air density vs altitude",
                        "falls exponentially - roughly halving every 5.5 km; the inset zooms in on the first 100 km")
    heights = [h * 1000.0 for h in range(0, 1001)]          # every km, 0-1,000 km
    ax.plot([h / 1000 for h in heights], [air_density(h) for h in heights], color=SLOTS[0], linewidth=2)
    ax.set_xlabel("Altitude (km)", color=INK_2)
    ax.set_ylabel("Air density (kg/m³)", color=INK_2)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1.3)
    altitude_ticks(ax, 1000)
    # Inset: the first 100 km, same linear axes. inset_axes takes its box
    # as fractions of the main plot (left, bottom, width, height).
    inset = ax.inset_axes([.38, .3, .58, .62])
    style(inset)
    near = [h * 250.0 for h in range(0, 401)]               # every 0.25 km, 0-100 km
    inset.plot([h / 1000 for h in near], [air_density(h) for h in near], color=SLOTS[0], linewidth=2)
    inset.set_xlim(0, 100)
    inset.set_ylim(0, 1.3)
    altitude_ticks(inset)
    # Mark where the air is down to a half, a tenth and a hundredth of
    # sea level - equal steps of height give equal FRACTIONS: exponential.
    for frac, word in ((.5, "half"), (.1, "a tenth"), (.01, "a hundredth")):
        h = next(x for x in near if air_density(x) <= 1.225 * frac)
        inset.plot(h / 1000, air_density(h), "o", markersize=6, color=SLOTS[0], markeredgecolor=SURFACE, markeredgewidth=1.5)
        inset.annotate(f"{word} at {h / 1000:.0f} km", (h / 1000, air_density(h)), textcoords="offset points",
                       xytext=(8, 4), fontsize=8, color=INK)
    inset.set_title("first 100 km", loc="left", color=INK_2, fontsize=9)
    save(fig, "Drag loss - air density.png")

    #  * Speed: each flight's speed (relative to the surface - the speed
    #    the air meets it at) as it climbs. Low down it's slow, so the thick
    #    air costs little; by the time it's fast the air is thin. The peak
    #    of the drag-loss graph is where the two cross over. Above the
    #    ~200 km parking orbit the coast up to 1,000 km trades speed for
    #    height, so the speed falls again.
    fig, (ax,) = figure("Speed vs altitude",
                        "speed relative to the surface - the speed the air meets the rocket at - through the climb")
    for color, (payload, rows, reached) in flights:
        keep = climb(rows, 1_010_000)
        if not keep:
            continue
        ax.plot(*broken(keep, lambda r: r["height"] / 1000, lambda r: r["velocity"]), color=color, linewidth=2,
                label=label(payload, reached), solid_capstyle="round")
    ax.set_xlabel("Altitude (km)", color=INK_2)
    ax.set_ylabel("Speed relative to the surface (m/s)", color=INK_2)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0)
    altitude_ticks(ax, 1000)
    legend(ax, loc="lower right")   # the empty corner: the climb fills the left, the coast the top
    save(fig, "Drag loss - velocity.png")


def run():
    """Draws every rocket in ROCKETS that has flight data."""
    global ROCKET, DATA, OUT
    for rocket in ROCKETS:
        ROCKET = rocket
        DATA = HERE / "CSV data" / rocket["folder"] / "Flight data"
        OUT = HERE / "CSV data" / rocket["folder"] / "Flight efficiency"
        if any(DATA.glob(f"{rocket['name']} - * t payload*.csv")):
            print("--", rocket["name"])
            main()


if __name__ == "__main__":
    run()

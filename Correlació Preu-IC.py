import re
import warnings
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from bs4 import BeautifulSoup
from scipy import stats
from collections import defaultdict

warnings.filterwarnings("ignore")

N_YEARS = 2

# =====================================================
# 1. CARBON INTENSITY — fitxers locals pickle
#    → resolució HORÀRIA (no diària)
# =====================================================

print("=" * 55)
print("1/3  Carregant dades de Carbon Intensity...")
print("=" * 55)

path = Path("/data/cms/scratch/cpu_freq/redata_watnnet/historico_wattnet")
files_ci = sorted(path.rglob("footprint_life-cycle*.pkl"))
print(f"Fitxers trobats: {len(files_ci)}")

series_list = []
for f in files_ci:
    try:
        s = pd.read_pickle(f)
        series_list.append(s)
        print(f"  ✓ {f.name}  →  {len(s):,} registres  [{s.index.min()} – {s.index.max()}]")
    except Exception as e:
        print(f"  ✗ {f.name}: {e}")

carbon = pd.concat(series_list).sort_index()
carbon = carbon[~carbon.index.duplicated(keep="first")]
print(f"\nTotal registres únics: {len(carbon):,}")

# Filtre darrers N_YEARS
cutoff_utc = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=N_YEARS)
carbon = carbon[carbon.index >= cutoff_utc]
print(f"Registres darrers {N_YEARS} anys: {len(carbon):,}")

# Convertir a hora local de Madrid i resample horari
carbon_local = carbon.tz_convert("Europe/Madrid")
hourly_ci = carbon_local.resample("h").mean()
hourly_ci.index = hourly_ci.index.tz_localize(None)
hourly_ci.name = "carbon"

print(f"Hores de carbon intensity: {len(hourly_ci):,}")
print(f"Rang: {hourly_ci.index.min()} → {hourly_ci.index.max()}")

# =====================================================
# 2. PREU ELÈCTRIC — OMIE
#    → resolució HORÀRIA (detecta format quarts o hores)
# =====================================================

print("\n" + "=" * 55)
print("2/3  Descarregant dades OMIE...")
print("=" * 55)

BASE = "https://www.omie.es"
URL_OMIE = (
    "https://www.omie.es/en/file-access-list"
    "?parents=/Day-ahead%20Market/1.%20Prices"
    "&dir=%20Day-ahead%20market%20hourly%20prices%20in%20Spain"
    "&realdir=marginalpdbc"
)

html = requests.get(URL_OMIE).text
soup = BeautifulSoup(html, "html.parser")

files_omie = []
for a in soup.find_all("a", href=True):
    name = a.get_text(strip=True)
    if re.match(r"marginalpdbc_\d{8}\.1", name):
        files_omie.append({"file": name, "url": BASE + a["href"]})

files_omie = pd.DataFrame(files_omie)
if len(files_omie) == 0:
    raise Exception("No s'han trobat fitxers OMIE.")

files_omie["date"] = pd.to_datetime(
    files_omie["file"].str.extract(r"(\d{8})")[0], format="%Y%m%d"
)

cutoff_naive = pd.Timestamp.today().normalize() - pd.DateOffset(years=N_YEARS)
files_omie = (
    files_omie
    .sort_values("date")
    .query("date >= @cutoff_naive")
    .reset_index(drop=True)
)

print(f"Fitxers seleccionats: {len(files_omie)}")
print(f"Període: {files_omie['date'].min().date()} → {files_omie['date'].max().date()}\n")

rows_omie = []
n_hourly = 0
n_quarterly = 0

for i, f in files_omie.iterrows():
    print(f"  [{i+1}/{len(files_omie)}] {f['file']}", end="\r")
    try:
        txt = requests.get(f["url"], timeout=30).text

        # Agrupar períodes per dia per detectar el format
        day_periods = defaultdict(list)
        for line in txt.splitlines():
            if line.startswith("MARGINALPDBC") or line.strip() in ("", "*"):
                continue
            parts = line.strip().rstrip(";").split(";")
            if len(parts) < 5:
                continue
            try:
                year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
                period = int(parts[3])
                price = float(parts[4])
                day_periods[(year, month, day)].append((period, price))
            except Exception:
                continue

        for (year, month, day), periods in day_periods.items():
            n_periods = max(p for p, _ in periods)
            if n_periods == 24:
                # Format horari: període 1 = hora 0, ..., període 24 = hora 23
                n_hourly += 1
                for period, price in periods:
                    ts = pd.Timestamp(year, month, day) + pd.Timedelta(hours=period - 1)
                    rows_omie.append({"datetime": ts, "price": price})
            else:
                # Format quarts d'hora: període 1 = 00:00, ..., període 96 = 23:45
                n_quarterly += 1
                for period, price in periods:
                    ts = (pd.Timestamp(year, month, day)
                          + pd.Timedelta(minutes=(period - 1) * 15))
                    rows_omie.append({"datetime": ts, "price": price})

    except Exception as e:
        print(f"\n  Error: {e}")

df_omie = pd.DataFrame(rows_omie)
print(f"\nRegistres OMIE carregats: {len(df_omie):,}")
print(f"  Dies en format horari (24h):      {n_hourly:,}")
print(f"  Dies en format quarts d'hora (96): {n_quarterly:,}")

# Agregar a hora (els quarts ja quedaran agregats, els horaris no canvien)
df_omie["datetime_h"] = df_omie["datetime"].dt.floor("h")
omie_hourly = (
    df_omie.groupby("datetime_h")["price"]
    .mean()
    .rename("price")
)

print(f"Hores OMIE: {len(omie_hourly):,}")
print(f"Rang: {omie_hourly.index.min()} → {omie_hourly.index.max()}")

# =====================================================
# 3. FUSIÓ HORÀRIA I CORRELACIÓ
# =====================================================

print("\n" + "=" * 55)
print("3/3  Fusionant i calculant correlació horària...")
print("=" * 55)

hourly_ci   = hourly_ci[~hourly_ci.index.duplicated(keep="first")]
omie_hourly = omie_hourly[~omie_hourly.index.duplicated(keep="first")]

# Eliminar dies parcials: començar des del primer dia complet comú
cutoff_full = max(
    hourly_ci.index.normalize().min() + pd.Timedelta(days=1),
    omie_hourly.index.normalize().min() + pd.Timedelta(days=1),
)
print(f"Primer dia complet: {cutoff_full.date()}")
hourly_ci   = hourly_ci[hourly_ci.index >= cutoff_full]
omie_hourly = omie_hourly[omie_hourly.index >= cutoff_full]

df = pd.DataFrame({
    "price":  omie_hourly,
    "carbon": hourly_ci,
}).dropna()

print(f"Hores amb ambdues variables: {len(df):,}")
print(f"Rang: {df.index.min()} → {df.index.max()}")

df["hour"] = df.index.hour

# Diagnòstic
print("\nHores disponibles per juny (ha de mostrar 0–23):")
print(df[df.index.month == 6]["hour"].value_counts().sort_index())

r_pearson,  p_pearson  = stats.pearsonr(df["carbon"], df["price"])
r_spearman, p_spearman = stats.spearmanr(df["carbon"], df["price"])
slope, intercept, *_   = stats.linregress(df["carbon"], df["price"])

print(f"\n  Pearson  r = {r_pearson:+.4f}   p = {p_pearson:.2e}")
print(f"  Spearman r = {r_spearman:+.4f}   p = {p_spearman:.2e}")
print(f"  Pendent regressió: {slope:.3f} €/MWh per gCO₂eq/kWh")

hourly_r = df.groupby("hour").apply(
    lambda g: stats.pearsonr(g["carbon"], g["price"])[0] if len(g) > 10 else np.nan
).rename("pearson_r")

print(f"\nCorrelació per hora del dia:")
print(hourly_r.to_string())

# =====================================================
# 4. GRÀFIQUES
# =====================================================

plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(18, 12))
gs  = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32)

ax_scatter = fig.add_subplot(gs[0, 0])
ax_ts      = fig.add_subplot(gs[0, 1])
ax_rhour   = fig.add_subplot(gs[1, 0])
ax_heat    = fig.add_subplot(gs[1, 1])

# ── Scatter horari ────────────────────────────────────────────────────────
ax = ax_scatter
hour_norm = df["hour"] / 23
colors = plt.cm.plasma(hour_norm)

ax.scatter(df["carbon"], df["price"], c=colors, alpha=0.25, s=8, linewidths=0, zorder=3)

x_range = np.linspace(df["carbon"].min(), df["carbon"].max(), 200)
n = len(df)
se = np.sqrt(
    np.sum((df["price"] - (slope * df["carbon"] + intercept))**2) / (n - 2)
) * np.sqrt(1/n + (x_range - df["carbon"].mean())**2 /
            np.sum((df["carbon"] - df["carbon"].mean())**2))
t_crit = stats.t.ppf(0.975, df=n - 2)
ax.plot(x_range, slope * x_range + intercept,
        color="firebrick", linewidth=2.0, zorder=4,
        label=f"y = {slope:.2f}x + {intercept:.1f}")
ax.fill_between(x_range,
                slope * x_range + intercept - t_crit * se,
                slope * x_range + intercept + t_crit * se,
                alpha=0.12, color="firebrick", label="IC 95%")

textstr = (
    f"Pearson  r = {r_pearson:+.3f}  (p={p_pearson:.2e})\n"
    f"Spearman r = {r_spearman:+.3f}  (p={p_spearman:.2e})\n"
    f"n = {n:,} hores"
)
ax.text(0.04, 0.97, textstr, transform=ax.transAxes, fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))

sm = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, 23))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.85)
cbar.set_label("Hora del dia", fontsize=9)
cbar.set_ticks([0, 6, 12, 18, 23])

ax.set_xlabel("Carbon Intensity (gCO₂eq/kWh)", fontsize=10)
ax.set_ylabel("Preu elèctric (€/MWh)", fontsize=10)
ax.set_title("Scatter horari\nEmissions vs. Preu (color = hora)", fontsize=12, fontweight="bold")
ax.legend(loc="lower right", fontsize=8)

# ── Sèrie temporal (mostra darrers 30 dies per llegibilitat) ─────────────
ax = ax_ts
tail = df[df.index >= df.index.max() - pd.Timedelta(days=30)]

ax2r = ax.twinx()
ax.plot(tail.index, tail["carbon"], color="steelblue", linewidth=0.8, alpha=0.8, label="Carbon intensity")
ax2r.plot(tail.index, tail["price"], color="firebrick", linewidth=0.8, alpha=0.8, label="Preu OMIE")

ax.set_ylabel("Carbon Intensity (gCO₂eq/kWh)", color="steelblue", fontsize=9)
ax2r.set_ylabel("Preu (€/MWh)", color="firebrick", fontsize=9)
ax.tick_params(axis="y", labelcolor="steelblue")
ax2r.tick_params(axis="y", labelcolor="firebrick")
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right", fontsize=7)
ax.set_title("Evolució darrers 30 dies (resolució horària)", fontsize=12, fontweight="bold")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2r.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

# ── Correlació de Pearson per hora del dia ───────────────────────────────
ax = ax_rhour
bar_colors = plt.cm.RdYlGn((hourly_r.values + 1) / 2)
ax.bar(hourly_r.index, hourly_r.values, color=bar_colors, edgecolor="white", linewidth=0.4)
ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
ax.axhline(r_pearson, color="steelblue", linewidth=1.2, linestyle=":",
           label=f"Global r = {r_pearson:.3f}")
ax.set_xlabel("Hora del dia", fontsize=10)
ax.set_ylabel("Pearson r", fontsize=10)
ax.set_title("Correlació per franja horària", fontsize=12, fontweight="bold")
ax.set_xticks(range(0, 24, 2))
ax.set_ylim(-0.2, 1.0)
ax.legend(fontsize=8)

# ── Heatmap: hora vs mes, mediana del preu ───────────────────────────────
ax = ax_heat
df["month"] = df.index.month
pivot = df.pivot_table(values="price", index="hour", columns="month", aggfunc="median")

n_nan = pivot.isna().sum().sum()
if n_nan > 0:
    print(f"\n⚠️  Encara hi ha {n_nan} cel·les NaN al pivot!")
else:
    print("\n✓ Pivot sense NaN — heatmap complet.")

im = ax.imshow(pivot, aspect="auto", cmap="RdYlGn_r", origin="upper")
ax.set_xlabel("Mes", fontsize=10)
ax.set_ylabel("Hora del dia", fontsize=10)
ax.set_title("Mediana del preu (€/MWh)\nhora × mes", fontsize=12, fontweight="bold")
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([
    ["Gen","Feb","Mar","Abr","Mai","Jun","Jul","Ago","Set","Oct","Nov","Des"][m-1]
    for m in pivot.columns
], fontsize=8)
ax.set_yticks(range(0, 24, 3))
ax.set_yticklabels([f"{h:02d}h" for h in range(0, 24, 3)], fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02).set_label("€/MWh", fontsize=9)

plt.suptitle(
    f"Correlació Horària Emissions–Preu Elèctric · Espanya · Darrers {N_YEARS} anys",
    fontsize=14, fontweight="bold", y=1.01
)
plt.savefig("correlacio_horaria_preu_emissions.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGràfica guardada: correlacio_horaria_preu_emissions.png")

# =====================================================
# 5. EXPORTAR
# =====================================================

df.drop(columns=["hour", "month"]).to_csv("dades_correlacio_horaria_preu_emissions.csv")
print("Dades exportades: dades_correlacio_horaria_preu_emissions.csv")

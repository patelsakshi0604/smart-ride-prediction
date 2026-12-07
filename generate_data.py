"""
Generate a realistic hourly ride dataset (like Ola / Uber trip logs aggregated by hour and zone).

Each row = one zone in one hour, with the number of ride requests and the average fare multiplier.
Demand follows real patterns: morning/evening rush hours, weekend nights, rain, holidays,
and zone differences (airport, downtown, university...).

To use a real dataset instead (e.g. NYC TLC trip records), aggregate it to the same columns:
timestamp, zone, temperature, is_raining, is_holiday, drivers_online, rides, surge
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

ZONES = {
    # name: (base demand per hour, weekday rush strength, weekend night strength)
    "Downtown":   (55, 1.0, 1.2),
    "Airport":    (35, 0.4, 0.3),
    "University": (25, 0.6, 1.0),
    "Suburbs":    (18, 1.1, 0.4),
    "Waterfront": (22, 0.3, 1.4),
}

hours = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")
holidays = pd.to_datetime(["2025-01-01", "2025-02-17", "2025-04-18", "2025-05-19", "2025-07-01",
                           "2025-08-04", "2025-09-01", "2025-10-13", "2025-11-11", "2025-12-25", "2025-12-26"])

# Daily weather: temperature by season + rainy days (more in winter)
days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
doy = days.dayofyear.values
temp_day = 10 - 8 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 2.5, len(days))
rain_prob = 0.45 + 0.25 * np.cos(2 * np.pi * (doy - 15) / 365)
rain_day = rng.random(len(days)) < rain_prob * 0.6
weather = pd.DataFrame({"date": days.date, "temp_day": temp_day, "rain_day": rain_day})

rows = []
for zone, (base, rush, night) in ZONES.items():
    df = pd.DataFrame({"timestamp": hours})
    df["zone"] = zone
    h = df.timestamp.dt.hour.values
    dow = df.timestamp.dt.dayofweek.values
    weekend = dow >= 5

    # Hour-of-day profile
    weekday_profile = (0.25 + 0.9 * rush * np.exp(-((h - 8.5) ** 2) / 3)
                       + 1.0 * rush * np.exp(-((h - 17.5) ** 2) / 4)
                       + 0.45 * np.exp(-((h - 13) ** 2) / 8))
    weekend_profile = (0.3 + 0.55 * np.exp(-((h - 14) ** 2) / 12)
                       + 1.1 * night * np.exp(-(((h + 2) % 24 - 1.5) ** 2) / 3))
    profile = np.where(weekend, weekend_profile, weekday_profile)
    # Friday night boost
    profile += np.where((dow == 4) & (h >= 20), 0.6 * night, 0)

    # Airport has flight waves
    if zone == "Airport":
        profile += 0.5 * np.exp(-((h - 6) ** 2) / 2) + 0.5 * np.exp(-((h - 21) ** 2) / 3)

    d = df.timestamp.dt.date
    w = weather.set_index("date").loc[d]
    temp = w.temp_day.values + 4 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 1, len(df))
    raining = w.rain_day.values & (rng.random(len(df)) < 0.7)
    is_holiday = df.timestamp.dt.normalize().isin(holidays).values

    # Summer tourism for waterfront, term time for university
    month = df.timestamp.dt.month.values
    season = np.ones(len(df))
    if zone == "Waterfront":
        season += 0.5 * np.isin(month, [6, 7, 8])
    if zone == "University":
        season -= 0.45 * np.isin(month, [5, 6, 7, 8])

    lam = base * profile * season
    lam *= np.where(raining, 1.35, 1.0)
    lam *= np.where(is_holiday, 0.75 if zone != "Airport" else 1.3, 1.0)
    lam *= 1 + 0.004 * np.arange(len(df)) / 24 / 30  # slow growth over the year
    rides = rng.poisson(lam)

    # Supply: drivers online follow a smoother curve, fewer at night
    drivers = np.maximum(3, (base * (0.5 + 0.6 * np.exp(-((h - 15) ** 2) / 30)) * season
                             * rng.normal(1, 0.08, len(df)))).round()
    ratio = rides / drivers
    surge = np.clip(1 + 0.55 * np.maximum(0, ratio - 1.1) + rng.normal(0, 0.04, len(df)), 1.0, 3.0).round(2)

    df["temperature"] = temp.round(1)
    df["is_raining"] = raining.astype(int)
    df["is_holiday"] = is_holiday.astype(int)
    df["drivers_online"] = drivers.astype(int)
    df["rides"] = rides
    df["surge"] = surge
    rows.append(df)

data = pd.concat(rows).sort_values(["timestamp", "zone"]).reset_index(drop=True)
data.to_csv("data/ride_data.csv", index=False)
print(f"Saved data/ride_data.csv  ->  {len(data):,} rows, {data.zone.nunique()} zones, "
      f"{data.timestamp.min():%Y-%m-%d} to {data.timestamp.max():%Y-%m-%d}")
print(data.head(8).to_string(index=False))

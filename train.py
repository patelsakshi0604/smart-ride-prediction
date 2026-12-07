"""
Smart Ride Prediction System
Predicts hourly ride demand (number of rides) and surge pricing per zone using neural networks
built in TensorFlow/Keras. Compares a baseline and three network versions.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

tf.random.set_seed(7)
np.random.seed(7)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, ORANGE, GREY, GREEN = "#3f6f8a", "#d98b5f", "#9aa5b1", "#5c9a74"
os.makedirs("outputs", exist_ok=True)

# ------------------------------------------------------------------ 1. Load & clean
df = pd.read_csv("data/ride_data.csv", parse_dates=["timestamp"])
print("=" * 70)
print("1. LOAD AND CLEAN")
print("=" * 70)
print(f"Rows: {len(df):,}   Columns: {list(df.columns)}")
print(f"Missing values: {int(df.isna().sum().sum())}   Duplicates: {df.duplicated().sum()}")
df = df.drop_duplicates().sort_values(["zone", "timestamp"]).reset_index(drop=True)

# ------------------------------------------------------------------ 2. Explore
print("\n" + "=" * 70)
print("2. EXPLORE")
print("=" * 70)
df["hour"] = df.timestamp.dt.hour
df["dow"] = df.timestamp.dt.dayofweek
df["month"] = df.timestamp.dt.month
df["is_weekend"] = (df.dow >= 5).astype(int)
print("Average rides per hour by zone:")
print(df.groupby("zone").rides.mean().round(1).sort_values(ascending=False).to_string())
print(f"\nRain effect: {df[df.is_raining==1].rides.mean():.1f} rides/hr when raining vs "
      f"{df[df.is_raining==0].rides.mean():.1f} when dry")
peak = df.groupby(["is_weekend", "hour"]).rides.mean()
print(f"Busiest weekday hour: {peak[0].idxmax()}:00   Busiest weekend hour: {peak[1].idxmax()}:00")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for w, c, lbl in [(0, BLUE, "Weekday"), (1, ORANGE, "Weekend")]:
    axes[0].plot(peak[w].index, peak[w].values, color=c, lw=2.2, label=lbl)
axes[0].set(title="Average ride demand by hour", xlabel="Hour of day", ylabel="Rides per zone-hour")
axes[0].legend(frameon=False)
heat = df.pivot_table(index="dow", columns="hour", values="rides", aggfunc="mean")
im = axes[1].imshow(heat, aspect="auto", cmap="Blues")
axes[1].set(title="Demand heatmap (day x hour)", xlabel="Hour of day",
            yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
fig.colorbar(im, ax=axes[1], fraction=0.03)
plt.tight_layout(); plt.savefig("outputs/01_demand_patterns.png"); plt.close()

# ------------------------------------------------------------------ 3. Feature engineering
print("\n" + "=" * 70)
print("3. FEATURE ENGINEERING")
print("=" * 70)
for col, period in [("hour", 24), ("dow", 7), ("month", 12)]:
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
df["is_rush_hour"] = ((df.is_weekend == 0) & df.hour.isin([7, 8, 9, 16, 17, 18, 19])).astype(int)
df["is_night_out"] = ((df.dow.isin([4, 5])) & (df.hour >= 21) | (df.dow.isin([5, 6])) & (df.hour <= 2)).astype(int)
g = df.groupby("zone").rides
df["rides_lag_1h"] = g.shift(1)
df["rides_lag_24h"] = g.shift(24)
df["rides_lag_168h"] = g.shift(168)
df["rides_roll_3h"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
df["rides_roll_24h"] = g.transform(lambda s: s.shift(1).rolling(24).mean())
df = pd.get_dummies(df, columns=["zone"], prefix="zone", dtype=int).dropna().reset_index(drop=True)
zone_cols = [c for c in df.columns if c.startswith("zone_")]

TIME_FEATS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
              "is_weekend", "is_rush_hour", "is_night_out", "is_holiday", "is_raining", "temperature"] + zone_cols
LAG_FEATS = ["rides_lag_1h", "rides_lag_24h", "rides_lag_168h", "rides_roll_3h", "rides_roll_24h", "drivers_online"]
ALL_FEATS = TIME_FEATS + LAG_FEATS
print(f"Time & location features ({len(TIME_FEATS)}): cyclic hour/day/month, rush hour, night-out, "
      f"weather, holiday, {len(zone_cols)} zone flags")
print(f"History features ({len(LAG_FEATS)}): {', '.join(LAG_FEATS)}")

# Time-based split (no shuffling - we predict the future from the past)
train = df[df.timestamp < "2025-10-01"]
val = df[(df.timestamp >= "2025-10-01") & (df.timestamp < "2025-11-01")]
test = df[df.timestamp >= "2025-11-01"]
print(f"\nTrain: Jan-Sep ({len(train):,} rows)   Validation: Oct ({len(val):,})   Test: Nov-Dec ({len(test):,})")

def xy(frame, feats, scaler=None):
    X = frame[feats].values.astype("float32")
    if scaler is None:
        scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler

y_tr, y_va, y_te = train.rides.values, val.rides.values, test.rides.values
s_tr, s_va, s_te = train.surge.values, val.surge.values, test.surge.values

results = {}
histories = {}

def report(name, pred_r, pred_s=None):
    mae = mean_absolute_error(y_te, pred_r)
    r2 = r2_score(y_te, pred_r)
    entry = {"rides_MAE": round(mae, 2), "rides_R2": round(r2, 3)}
    if pred_s is not None:
        entry["surge_MAE"] = round(mean_absolute_error(s_te, pred_s), 3)
    results[name] = entry
    extra = f"   surge MAE {entry['surge_MAE']:.3f}" if pred_s is not None else ""
    print(f"   -> Test rides MAE {mae:6.2f}   R2 {r2:.3f}{extra}")

# ------------------------------------------------------------------ 4. Models
print("\n" + "=" * 70)
print("4. TRAIN AND COMPARE MODELS")
print("=" * 70)

print("\n[Baseline A] Same hour last week")
report("Baseline: last week", test.rides_lag_168h.values)

print("[Baseline B] Linear regression (all features)")
Xtr, sc = xy(train, ALL_FEATS); Xte, _ = xy(test, ALL_FEATS, sc)
report("Linear regression", LinearRegression().fit(Xtr, y_tr).predict(Xte))

early = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss")

# v1: small network, time & location features only
print("\n[NN v1] Small dense network, time + location features only")
Xtr, sc = xy(train, TIME_FEATS); Xva, _ = xy(val, TIME_FEATS, sc); Xte, _ = xy(test, TIME_FEATS, sc)
m1 = keras.Sequential([keras.Input((Xtr.shape[1],)), keras.layers.Dense(16, activation="relu"),
                       keras.layers.Dense(1)])
m1.compile(keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
h = m1.fit(Xtr, y_tr, validation_data=(Xva, y_va), epochs=40, batch_size=256, verbose=0, callbacks=[early])
histories["NN v1"] = h.history
print(f"   trained {len(h.history['loss'])} epochs, params {m1.count_params():,}")
report("NN v1 (small, time only)", m1.predict(Xte, verbose=0).ravel())

# v2: deeper network + history features
print("[NN v2] Deeper network + demand history features")
Xtr, sc = xy(train, ALL_FEATS); Xva, _ = xy(val, ALL_FEATS, sc); Xte, _ = xy(test, ALL_FEATS, sc)
m2 = keras.Sequential([keras.Input((Xtr.shape[1],)),
                       keras.layers.Dense(64, activation="relu"),
                       keras.layers.Dense(32, activation="relu"),
                       keras.layers.Dense(1)])
m2.compile(keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
h = m2.fit(Xtr, y_tr, validation_data=(Xva, y_va), epochs=60, batch_size=256, verbose=0, callbacks=[early])
histories["NN v2"] = h.history
print(f"   trained {len(h.history['loss'])} epochs, params {m2.count_params():,}")
report("NN v2 (deeper + history)", m2.predict(Xte, verbose=0).ravel())

# v3: multi-output network: predicts demand AND surge, with batch norm + dropout, Huber loss
print("[NN v3] Multi-output network (demand + surge), BatchNorm, Dropout, Huber loss")
inp = keras.Input((Xtr.shape[1],))
x = keras.layers.Dense(128, activation="relu")(inp)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Dropout(0.15)(x)
x = keras.layers.Dense(64, activation="relu")(x)
x = keras.layers.Dropout(0.1)(x)
x = keras.layers.Dense(32, activation="relu")(x)
out_r = keras.layers.Dense(1, activation="softplus", name="rides")(x)
out_s = keras.layers.Dense(1, name="surge")(x)
m3 = keras.Model(inp, [out_r, out_s])
m3.compile(keras.optimizers.Adam(1e-3),
           loss={"rides": keras.losses.Huber(delta=5.0), "surge": "mse"},
           loss_weights={"rides": 1.0, "surge": 20.0},
           metrics={"rides": "mae", "surge": "mae"})
lr = keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=0)
h = m3.fit(Xtr, {"rides": y_tr, "surge": s_tr}, validation_data=(Xva, {"rides": y_va, "surge": s_va}),
           epochs=80, batch_size=256, verbose=0, callbacks=[keras.callbacks.EarlyStopping(
               patience=8, restore_best_weights=True), lr])
histories["NN v3"] = {"loss": h.history["rides_mae"], "val_loss": h.history["val_rides_mae"]}
print(f"   trained {len(h.history['loss'])} epochs, params {m3.count_params():,}")
p_r, p_s = m3.predict(Xte, verbose=0)
report("NN v3 (multi-output)", p_r.ravel(), p_s.ravel())
m3.save("outputs/ride_model_v3.keras")

# ------------------------------------------------------------------ 5. Results
print("\n" + "=" * 70)
print("5. RESULTS ON TEST SET (Nov-Dec 2025, unseen data)")
print("=" * 70)
res = pd.DataFrame(results).T
print(res.to_string())
best = res.rides_MAE.idxmin()
v1 = results["NN v1 (small, time only)"]["rides_MAE"]
print(f"\nBest model: {best}")
print(f"Improvement over first network (v1): {100 * (v1 - results[best]['rides_MAE']) / v1:.1f}% lower error")
json.dump(results, open("outputs/results.json", "w"), indent=2)

# Charts: model comparison
fig, ax = plt.subplots(figsize=(8, 3.8))
names = list(results)
vals = [results[n]["rides_MAE"] for n in names]
colors = [GREY, GREY, "#a9c3d1", "#6f98ae", BLUE]
bars = ax.barh(names, vals, color=colors)
ax.bar_label(bars, fmt="%.2f", padding=4)
ax.invert_yaxis()
ax.set(title="Test error by model (lower is better)", xlabel="Mean absolute error (rides per zone-hour)")
plt.tight_layout(); plt.savefig("outputs/03_model_comparison.png"); plt.close()

# Training curves
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
for ax, (n, hh) in zip(axes, histories.items()):
    key_t = "mae" if "mae" in hh else "loss"
    key_v = "val_mae" if "val_mae" in hh else "val_loss"
    ax.plot(hh[key_t], color=BLUE, lw=2, label="train")
    ax.plot(hh[key_v], color=ORANGE, lw=2, label="validation")
    ax.set(title=f"{n} training", xlabel="Epoch", ylabel="MAE (rides)")
    ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("outputs/02_training_curves.png"); plt.close()

# Actual vs predicted for one week in Downtown
test = test.copy()
test["pred_rides"] = p_r.ravel()
test["pred_surge"] = p_s.ravel()
dt = test[(test.zone_Downtown == 1) & (test.timestamp >= "2025-11-10") & (test.timestamp < "2025-11-17")]
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].plot(dt.timestamp, dt.rides, color=GREY, lw=1.6, label="Actual")
axes[0].plot(dt.timestamp, dt.pred_rides, color=BLUE, lw=1.8, label="Predicted (NN v3)")
axes[0].set(title="Downtown, week of 10 Nov 2025: ride demand", ylabel="Rides per hour")
axes[0].legend(frameon=False, loc="upper left")
axes[1].plot(dt.timestamp, dt.surge, color=GREY, lw=1.6, label="Actual")
axes[1].plot(dt.timestamp, dt.pred_surge, color=ORANGE, lw=1.8, label="Predicted (NN v3)")
axes[1].set(title="Surge price multiplier", ylabel="Surge x")
axes[1].legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig("outputs/04_actual_vs_predicted.png"); plt.close()

# Sample forecast table
sample = dt[dt.timestamp.dt.date == pd.Timestamp("2025-11-14").date()].iloc[6:22:2]
print("\nSample forecast: Downtown, Friday 14 Nov 2025")
print(pd.DataFrame({"time": sample.timestamp.dt.strftime("%H:%M"),
                    "actual_rides": sample.rides.values,
                    "predicted_rides": sample.pred_rides.astype(float).round(1).values,
                    "actual_surge": sample.surge.values,
                    "predicted_surge": sample.pred_surge.astype(float).round(2).values}).to_string(index=False))
print("\nSaved charts and model to outputs/")

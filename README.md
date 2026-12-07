# Smart Ride Prediction System

Predicts hourly ride demand and surge pricing per city zone (like Ola / Uber) with neural networks in TensorFlow/Keras.

## What it does
1. **Cleans and explores** a year of hourly trip data for 5 zones (43,800 rows): rush-hour peaks, weekend nights, rain effect.
2. **Engineers features**: cyclic hour/day/month encodings, rush-hour and night-out flags, weather, holidays, zone, and demand history (last hour, same hour yesterday / last week, rolling averages).
3. **Trains and compares models** on a time-based split (train Jan-Sep, validate Oct, test Nov-Dec):
   - Baselines: "same hour last week", linear regression
   - NN v1: small dense network, time features only
   - NN v2: deeper network + history features
   - NN v3: multi-output network predicting **demand and surge together** (BatchNorm, Dropout, Huber loss, LR scheduling)

## Results (test set, unseen Nov-Dec data)
| Model | Rides MAE | R² |
|---|---|---|
| Same hour last week | 6.00 | 0.74 |
| Linear regression | 4.94 | 0.83 |
| NN v1 (small) | ~5.3 | ~0.75 |
| NN v3 (multi-output) | **~3.8** | **~0.90** |

The final network has about 30% lower error than the first version and predicts surge within about ±0.05x on average (exact numbers vary slightly between runs).

## Run
```bash
pip install -r requirements.txt
python generate_data.py   # creates data/ride_data.csv
python train.py           # trains models, saves charts + model to outputs/
```

## Data
`generate_data.py` simulates realistic demand (rush hours, weekend nights, rain, holidays, seasonal zones, driver supply, surge). To use real trip records (e.g. NYC TLC), aggregate them to the same columns: `timestamp, zone, temperature, is_raining, is_holiday, drivers_online, rides, surge`.

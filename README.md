# 💻 Laptop Price Predictor

A Streamlit web app that estimates a laptop's price in Indian rupees (₹) from its specifications, using an Artificial Neural Network (ANN) trained with Keras/TensorFlow.

## Features

- Single-page, horizontal input form (brand, type, OS, resolution, CPU, GPU, storage, RAM, screen size, weight)
- Instant price estimate in ₹ with a rough ±10% range and a price tier label
- Optional brand-specific laptop image, with a built-in illustration as fallback
- Editable EUR → INR exchange rate and a log-target switch under **Advanced settings**

## Project structure

```
.
├── app.py                          # Streamlit app
├── requirements.txt                # Python dependencies
├── laptop_price_ann_model.keras    # Trained ANN
├── scaler.pkl                      # Fitted StandardScaler (Ram, Weight, Inches)
├── features_list.pkl               # Ordered list of the 337 model input columns
├── Laptop_Price_Predict.ipynb      # Training notebook
└── images/                         # (optional) laptop images, e.g. Dell.png, default.png
```

## Setup and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The model, scaler and feature list must sit in the same folder as `app.py`.

## Optional: laptop images

Create an `images/` folder and add files named after the brands in the dropdown, for example `Dell.png`, `HP.png`, `Apple.png`, `Lenovo.png`. Supported formats: png, jpg, jpeg, webp. Add `default.png` for a generic fallback. If no image is found, the app draws a built-in laptop illustration. Only use images you own or have the right to use.

## How it works

1. `features_list.pkl` holds the exact column order used in training. Column names such as `Company_Dell` are parsed to build the dropdown options.
2. Your selections become a single row: the chosen option's one-hot column is set to 1, everything else to 0. Categories whose column was dropped by `drop_first=True` appear as **Other (baseline)** and leave all of that column's dummies at 0.
3. `Ram`, `Weight` and `Inches` are standardised with `scaler.pkl`. The dummy columns are not scaled, as in training.
4. The ANN predicts the price in euros, which is multiplied by the EUR → INR rate (default ₹105, editable in Advanced settings; the rate is approximate, not live).

## Model details

| Item | Value |
|---|---|
| Dataset | `laptop_price.csv` (1,303 laptops, 13 columns) |
| Target | `Price_euros` (not log-transformed) |
| Preprocessing | `Ram`/`Weight` text cleaned to numbers; one-hot encoding with `drop_first=True` on Company, TypeName, ScreenResolution, Cpu, Memory, Gpu, OpSys; `laptop_ID` and `Product` dropped |
| Scaling | `StandardScaler` on Ram, Weight, Inches |
| Input features | 337 |
| Architecture | Dense 128 → 128 → 64 → 32 → 1, ReLU on the first three layers, Dropout 0.2 after each hidden layer |
| Training | Adam, MSE loss, batch size 32, 20% validation split, early stopping (patience 5), stopped at epoch 50 |
| Test results | MAE ≈ €177, MSE ≈ 76,873, R² ≈ 0.85 |

## Known limitations

- **Integer truncation in training:** the notebook runs `df_encoded.astype(int)`, which truncates `Inches`, `Weight` and `Price_euros` (for example 13.3 → 13, 1.37 kg → 1). The model therefore learned from whole-number screen sizes and weights, while the app currently passes decimal values. For best consistency, retrain without that cast, or round those inputs the same way.
- **Scaler fit before the split:** the scaler was fitted on the full dataset before the train/test split, which is a minor data leak.
- **Dataset age:** the data reflects laptops from around 2017–2018, so predictions will not match current market prices.
- **Rare categories:** many CPU, GPU and storage options appear only once or twice, so predictions for them are less reliable.
- **Exchange rate:** the default ₹105 per euro is approximate. Update it in Advanced settings.
- The ±10% range is a rough band, not a statistical confidence interval.

## Tech stack

Python, Streamlit, TensorFlow/Keras, scikit-learn, pandas, NumPy

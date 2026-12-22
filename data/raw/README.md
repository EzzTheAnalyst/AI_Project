# f1_2026_predictions

# 🏎️🏁 F1 Predictions 2026 - Machine Learning Model

Welcome to the **F1 Predictions 2026** repository! This project uses **machine learning, and FastF1 API data** to predict race outcomes for the 2026 Formula 1 season.

## 🚀 Project Overview
This repository contains an **XGBoost machine learning model** that predicts race results based on free practice performances, sprint results (when the weekend includes a sprint), and qualifying times. The model leverages:
- FastF1 API for free practice race data
- 2026 qualifying session results
- Feature engineering techniques to improve predictions
PS.: Over the season, I'll be adding additional features to improve our model as well

## 🔮 Do the Predictions Actually Work?
| Race       | Podium Predicted          | Actual              | Result                          |
|------------|---------------------------|---------------------|---------------------------------|
| Australia | 1.LEC/2.HAM/3.RUS       | 1.RUS/2.ANT/3.LEC  | 2/3 correct – 2 wrong positions |
| China   | 1.ANT/2.RUS/3.HAM        | 1.ANT/2.RUS/3.HAM  | 3/3 podium match |
| Japan   | 1.ANT/2.RUS/3.PIA        | 1.ANT/2.PIA/3.LEC  | 2/3 correct – 2 wrong positions |
| Miami   | 1.ANT/2.PIA/3.NOR        | 1.ANT/2.NOR/3.PIA  | 3/3 correct – 1 wrong position |
| Montreal   | 1.ANT/2.RUS/3.HAM        | 1.ANT/2.HAM/3.VER  | 2/3 correct – 2 wrong positions |
| Monaco   | 1.ANT/2.VER/3.HAM        | 1.ANT/2.HAM/3.HAD  | 2/3 correct – 2 wrong positions |
| Barcelona   | 1.RUS/2.NOR/3.PIA        | 1.HAM/2.RUS/3.NOR  | 2/3 correct – 2 wrong positions |
| Austria   | 1.RUS/2.LEC/3.HAM        | 1.RUS/2.VER/3.ANT  | 1/3 correct - 2 wrong positions |
| Britain   | 1.ANT/2.HAM/3.LEC        | 1.LEC/2.RUS/3.HAM  | 2/3 correct - 2 wrong positions |
| Belgium   | 1.ANT/2.VER/3.NOR        | 1.ANT/2.LEC/3.VER  | 2/3 correct - 2 wrong positions |
| Hungary   | 1.HAM/2.LEC/3.VER        | 1.NOR/2.VER/3.ANT  | 1/3 correct - 3 wrong positions |
| Nehterlands   | 1.NOR/2.RUS/3.ANT        | 1.NOR/2.ANT/3.RUS  | 2/3 correct - 1 wrong positions |
| Italy   | 1.RUS/2.LEC/3.HAM        | 1.ANT/2.RUS/3.VER  | 1/3 correct - 3 wrong positions |
| Spain   | 1.NOR/2.ANT/3.HAM        | 1.ANT/2.VER/3.NOR  | 2/3 correct - 3 wrong positions |
| Azerbaijan   | 1.RUS/2.HAM/3.VER        | 1.RUS/2.VER/3.HAD  | 2/3 correct - 2 wrong positions |
| Malasyia   | 1.VER/2.ANT/3.LEC        | 1.VER/2.ANT/3.HAM  | 2/3 correct - 1 wrong position |
| Singapore   | 1.VER/2.LEC/3.HAM        | 1.VER/2.LEC/3.ANT  | 2/3 correct - 1 wrong position |
| Mexico   | 1.LEC/2.HAM/3.ANT        | 1.VER/2.HAM/3.ANT  | 2/3 correct - 1 wrong position |
| Brazil   | 1.RUS/2.ANT/3.NOR        | 1.NOR/2.VER/3.HAD  | 1/3 correct - 3 wrong position |
| Las Vegas   | 1.ANT/2.VER/3.RUS        | 1.VER/2.NOR/3.PIA  | 1/3 correct - 3 wrong position |
| Qatar   | 1.ANT/2.NOR/3.RUS        | 1.ANT/2.RUS/3.PIA  | 2/3 correct - 2 wrong position |
| Abu Dhabi   | 1.VER/2.NOR/3.LEC        | 1.VER/2.PIA/3.ANT  | 1/3 correct - 2 wrong positions |


## 📊 Data Sources
- **FastF1 API**: Fetches lap time, and telemetry data.
- **2026 Qualifying Data**: Used for prediction


## 🔍 How It Works
1. **Data Collection**: The script pulls relevant F1 data using the FastF1 API.
2. **Preprocessing & Feature Engineering**: Converts lap times, normalizes driver names, and structures race data.
3. **Model Training**: A **XGBoosting Regressor** is trained using 2026 free practice, sprint (if included in the weekend), and qualifying results.
4. **Prediction**: The model predicts race times for 2026 and ranks drivers accordingly.
5. **Evaluation**: Model performance is measured using **Mean Absolute Error (MAE)**.
6. **Weather**: Prediction of how the weather is going to be like in case it rained or not in order to add wet multiplier factor.


## Setup
I use uv instead of pip, you can download it from [here](https://docs.astral.sh/uv/)

```bash
uv add fastf1 pandas numpy sklearn.model_selection xgboost sklearn.metrics sklearn.impute requests
```

For weather data, Create an account on [WeatherAPI](https://www.weatherapi.com/) and put your API key in the designated place, as the script doesn't work unless there's an API key

```bash
uv run .\1_melbourne_prediction.py
```

## ❓ FAQs
- Why am I not using historical data from the past years?
> This year marks the first time a completely new car has been introduced due to the new regulations, making it significantly different from previous years.


### Dependencies
- `fastf1`
- `numpy`
- `pandas`
- `scikit-learn`
- `XGBoost`
- `requests`

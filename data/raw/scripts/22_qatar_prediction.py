# importing needed libraries
import fastf1
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
import requests


"""
Qatar GP 2026 - Winner Prediction Model
===========================================


Approach: Train on Free Practice (FP1,FP2,FP3,Q)
Reasoning:
    - Qualifying: Best single-lap speed signal
    - FP: race-pace
    - Race weather (weather has a big effect on the tires and time race)
    - using both gives context to the model
"""

fp_sessions = {}
race_pace_sessions = {}                                                                                                 
for session_name in ["FP1","FP2", "FP3", "Q"]:
    session = fastf1.get_session(2026, "Qatar", session_name)
    session.load()


    # get each driver's personal best lap in the fp
    quick_laps = session.laps.pick_quicklaps()          
    fastest = (quick_laps.groupby("Driver")["LapTime"].min().reset_index().rename(columns={"LapTime":session_name}))            
    fastest[session_name] = fastest[session_name].dt.total_seconds()
    fp_sessions[session_name] = fastest

    # race pace: median lap time per driver (consistency signal)
    if session_name != "Q":  # qualifying is single-lap, not relevant for race pace
        median_col = f"{session_name}_median"
        race_pace = (quick_laps.groupby("Driver")["LapTime"].median().reset_index().rename(columns={"LapTime": median_col}))
        race_pace[median_col] = race_pace[median_col].dt.total_seconds()
        race_pace_sessions[median_col] = race_pace

# merge all FP on driver
df_fp = fp_sessions["FP1"]
for i in ["FP2","FP3", "Q"]:
    df_fp = df_fp.merge(fp_sessions[i], on="Driver", how="outer")

# merge race pace data
for col_name, race_pace_df in race_pace_sessions.items():
    df_fp = df_fp.merge(race_pace_df, on="Driver", how="outer")

# mean fastest lap across all 3 sessions with ignoring na values in case a driver missed a session
df_fp["fp_mean_best_lap"] = df_fp[["FP1","FP2","FP3","Q"]].mean(axis=1)

# mean race pace across FP sessions
df_fp["race_pace_median"] = df_fp[["FP1_median","FP2_median","FP3_median"]].mean(axis=1)

# to avoid training with NaN values
df_fp.dropna(inplace=True)


# creating a dataframe with the qualified people only and their best lap time
qualifying_2026 = pd.DataFrame({"Driver":

["ALB", "ALO", "ANT", "BEA", "BOR", "BOT", "CAM" ,"COL", "GAS", "HAM", "HAD" ,"HUL", "LAW", "LEC", "LIN", "NOR", "PER", "PIA", "RUS", "SAI", "STR" ,"VER"],
 
"QualifyingTime (s)": [ 84.552,     #ALB
                        84.710,     #ALO
                        81.823,     #ANT
                        83.367,     #BEA
                        83.654,     #BOR
                        85.363,     #BOT
                        83.863,     #CAM                        
                        83.659,     #COL
                        83.568,     #GAS
                        82.291,     #HAD  
                        83.108,     #HAM
                        83.899,     #HUL
                        83.134,     #LAW
                        82.955,     #LEC
                        83.032,     #LIN
                        82.175,     #NOR
                        85.799,     #PER
                        82.245,     #PIA
                        81.695,     #RUS
                        84.370,     #SAI
                        85.250,     #STR
                        82.332]     #VER
})

# weather data
API_KEY = ""
City = "Qatar"
date_of_race = "2026-11-29"                     # must follow YYYY-MM-DD
weather_url = f"http://api.weatherapi.com/v1/forecast.json?key={API_KEY}&q={City}&dt={date_of_race}"
response = requests.get(weather_url)
weather_data = response.json()
tempreature = weather_data["current"]["temp_c"]


# rain probability
race_time = "19:00"
try:
    forecast_day = weather_data["forecast"]["forecastday"][0]

    chance_of_rain = None

    for hour in forecast_day["hour"]:
        if hour["time"].endswith(f"{race_time}"):
            chance_of_rain = hour["chance_of_rain"]
except Exception as e:
    print("Error", e)


# rain laptime increase
if chance_of_rain >= 25 and chance_of_rain <= 50:
    wet_factor = 1.05
elif chance_of_rain >= 50 and chance_of_rain <= 70:
    wet_factor = 1.1
else:
    wet_factor = 1.3


# chances of rain multiplier
if chance_of_rain >= 0.70:
    qualifying_2026["QualifyingTime (s)"] = qualifying_2026["QualifyingTime (s)"] * wet_factor
elif chance_of_rain >= 50 and chance_of_rain <= 70:
    qualifying_2026["QualifyingTime (s)"] = qualifying_2026["QualifyingTime (s)"] * wet_factor
else:
    qualifying_2026["QualifyingTime (s)"]

# merge fp with qualifying times
merged_data = qualifying_2026.merge(df_fp, on="Driver", how="left")


# starting grid for drivers
merged_data["GridPos"] = merged_data["QualifyingTime (s)"].rank(method="first").astype(int)
grid_penalties = {
    "CAM":5
    }
for drv, places in grid_penalties.items():
    merged_data.loc[merged_data["Driver"] == drv, "GridPos"] += places

# re-ranking the grid
merged_data["GridPos"] = merged_data["GridPos"].rank(method="first").astype(int)



# fill na values with the recent time laps 
for col in ["FP1","FP2", "FP3", "fp_mean_best_lap"]:
    merged_data[col] = merged_data[col].fillna(merged_data["QualifyingTime (s)"])

# fill race pace NAs: use qualifying time + small offset as proxy (race pace is slower than quali)
for col in ["FP1_median","FP2_median", "FP3_median", "race_pace_median"]:
    merged_data[col] = merged_data[col].fillna(merged_data["QualifyingTime (s)"] + 1.0)

# define features (x) and target (y)
X = merged_data[["QualifyingTime (s)","FP1", "FP2", "FP3", "race_pace_median"]]
y = merged_data[["fp_mean_best_lap"]]


# impute missing values for features
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)


# train-test split
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.25, random_state=42)


# train XGBoost model
model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X_train, y_train)
merged_data["PredictedRacetime (s)"] = model.predict(X_imputed)


# sort results to find predicted winner
final_results = merged_data.sort_values(by=["PredictedRacetime (s)", "QualifyingTime (s)"]).reset_index(drop=True)
final_results["PredictedPos"] = final_results.index + 1
print(final_results[["Driver", "GridPos", "PredictedPos", "PredictedRacetime (s)"]])


# sort results and get top 3
print(f"\n Tempreature expected in the race is {tempreature} C")
print(f"\n Chance of rain: {chance_of_rain}%")
podium = final_results.loc[:7, ["Driver", "PredictedRacetime (s)"]]
print("="*50)
print("🏁 Qatar Race Prediction🏁")
print("="*50)
print("\n🏆 Predicted in the top 3 🏆 \n")
print(f"🥇 P1: {podium.iloc[0]['Driver']}")
print(f"🥈 P2: {podium.iloc[1]['Driver']}")
print(f"🥉 P3: {podium.iloc[2]['Driver']}")
y_pred = model.predict(X_test)
print(f"Model Error (MAE) : {mean_absolute_error(y_test, y_pred):.2f} seconds")


"""
Driver  GridPos  PredictedPos  PredictedRacetime (s)
0     ANT        2             1              82.638695
1     NOR        3             2              82.750626
2     RUS        1             3              82.820114
3     HAD        9             4              83.211426
4     VER        6             5              83.239021

Tempreature expected in the race is 27.2 C

Chance of rain: 12%
==================================================
🏁 Qatar Race Prediction🏁
==================================================

🏆 Predicted in the top 3 🏆 

🥇 P1: ANT
🥈 P2: NOR
🥉 P3: RUS
Model Error (MAE) : 4.44 seconds
"""
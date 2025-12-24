import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# --- 1. KONFIGURACIJA ---
warnings.filterwarnings("ignore")
pagrindinis_failas = "Life Expectancy Data.csv"

print("--- REGRESIJOS MODELIS: PRADEDAM ---")

# --- 2. DUOMENŲ RUOŠYBA ---
if not os.path.exists(pagrindinis_failas):
    print(f"KLAIDA: Failas '{pagrindinis_failas}' nerastas. Įmesk jį, sese. 🖕")
    exit()

df = pd.read_csv(pagrindinis_failas)
df.columns = df.columns.str.strip() # Išvalom tarpus pavadinimuose
df = df.dropna() # Šalinam tuščius įrašus
df = df.select_dtypes(include=[np.number]) # Tik skaičiai tinkami ANN

target = "Life expectancy"
X = df.drop(columns=[target])
y = df[target]

# --- 3. SKIRSTYMAS (TRAIN 64% / VAL 16% / TEST 20%) ---
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

# --- 4. SKALAVIMAS ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# --- 5. ANN ARCHITEKTŪRA ---
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1) # Išvestis be aktyvacijos (tiesinė), nes tai REGRESIJA
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

# --- 6. MOKYMAS ---
print("\nModelis mokosi...")
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=100,
    batch_size=32,
    verbose=1
)

# --- 7. METRIKŲ SKAIČIAVIMAS ---
y_pred = model.predict(X_test_scaled).flatten()

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100
r2 = r2_score(y_test, y_pred)

print("\n" + "="*40)
print("GALUTINĖS MODELIO METRIKOS (TEST SET):")
print(f"MSE (Kvadratinė klaida): {mse:.2f}")
print(f"MAE (Klaida metais):     {mae:.2f} m.")
print(f"MAPE (Klaida procentais): {mape:.2f} %")
print(f"R2 Score (Tikslumas):    {r2:.2f}")
print("="*40)

# --- 8. VIZUALIZACIJA ---
# Loss grafikas
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Mokymo MSE')
plt.plot(history.history['val_loss'], label='Validavimo MSE')
plt.title('Mokymosi kreivės (Loss Curve)')
plt.xlabel('Epochos')
plt.ylabel('Klaida (MSE)')
plt.legend()
plt.grid(True)
plt.savefig('loss_plot.png')

# Tikrovės vs Spėjimų grafikas
plt.figure(figsize=(10, 5))
plt.scatter(y_test, y_pred, alpha=0.5, color='darkblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Tikra vs Spėjama gyvenimo trukmė')
plt.xlabel('Tikra trukmė')
plt.ylabel('Modelio spėjimas')
plt.grid(True)
plt.savefig('predictions_compare.png')

print("\nGrafikai 'loss_plot.png' ir 'predictions_compare.png' sukurti.")
print("Viskas baigta. Sėkmės prezentacijoj, neapsikvailink. 🖕")
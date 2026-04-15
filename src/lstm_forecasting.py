import pandas as pd
import numpy as np
import tensorflow as tf
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
import matplotlib.pyplot as plt
import joblib
import os

TRAIN_DATA = '../data/preprocessed/train_final.csv'
TEST_DATA = '../data/preprocessed/test_final.csv'
MODEL_SAVE_PATH = '../models/tb_lstm_final.keras'

TARGET = 'TB_Incidence'
WINDOW_SIZE = 3
train_df = pd.read_csv(TRAIN_DATA)
test_df = pd.read_csv(TEST_DATA)

FACTORS = [
    'Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
    'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco'
]
lag_features = ['TB_Incidence_lag1']
trend_features = ['TB_Trend']

FEATURES = FACTORS + lag_features + trend_features + ['Is_Anomaly']
for col in FACTORS + lag_features + trend_features + ['TB_Incidence']:
    plt.figure(figsize=(6, 4))
    sns.histplot(train_df[col], bins=20, kde=True, color='skyblue')
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(f'../images/lstm_eda_hist_{col}.png', dpi=300)
    plt.close()

plt.figure(figsize=(12, 10))
sns.heatmap(train_df[FEATURES + [TARGET]].corr(), annot=True, cmap='RdBu_r', center=0)
plt.title("Correlation Heatmap - Train Set")
plt.tight_layout()
plt.savefig('../images/lstm_eda_correlation_heatmap.png', dpi=300)
plt.close()
def create_sequences(df, features, target, window_size):
    X, y, groups = [], [], []
    countries = df['Country'].unique()
    country_map = {c: i for i, c in enumerate(countries)}

    for country in countries:
        cdf = df[df['Country'] == country].sort_values('Year')

        if len(cdf) <= window_size:
            continue

        feat_arr = cdf[features].values
        target_arr = cdf[target].values

        for i in range(len(cdf) - window_size):
            X.append(feat_arr[i:i+window_size])
            y.append(target_arr[i+window_size])
            groups.append(country_map[country])

    return np.array(X, dtype='float32'), np.array(y, dtype='float32'), np.array(groups)

def build_model(window_size, feature_count):
    model = Sequential([
        Input(shape=(window_size, feature_count)),

        LSTM(64, return_sequences=True),
        Dropout(0.2),

        LSTM(32),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss='huber'
    )

    return model

def rolling_forecast(model, df, target_scaler):
    preds, actuals, years, countries = [], [], [], []

    for country in df['Country'].unique():
        cdf = df[df['Country'] == country].sort_values('Year')

        if len(cdf) <= WINDOW_SIZE:
            continue

        feat = cdf[FEATURES].values
        target = cdf[TARGET].values
        year = cdf['Year'].values

        for i in range(len(cdf) - WINDOW_SIZE):
            window = feat[i:i+WINDOW_SIZE].reshape(1, WINDOW_SIZE, len(FEATURES))
            pred = model.predict(window, verbose=0)[0][0]

            preds.append(max(pred, 0))  # avoid negative values
            actuals.append(target[i+WINDOW_SIZE])
            years.append(year[i+WINDOW_SIZE])
            countries.append(country)
    if len(preds) == 0:
        print(" No predictions generated. Check WINDOW_SIZE or data.")
        return [], [], [], []
    preds = target_scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()
    actuals = target_scaler.inverse_transform(np.array(actuals).reshape(-1,1)).flatten()

    return preds, actuals, years, countries

def train_lstm():

    target_scaler = joblib.load('../models/scaler_y.joblib')

    X, y, groups = create_sequences(train_df, FEATURES, TARGET, WINDOW_SIZE)

    print(f"Training on {X.shape[0]} sequences | Features: {X.shape[2]}")

    gkf = GroupKFold(n_splits=5)
    best_val_loss = np.inf

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n--- Fold {fold+1} ---")

        X_train_f, X_val_f = X[train_idx], X[val_idx]
        y_train_f, y_val_f = y[train_idx], y[val_idx]

        model = build_model(WINDOW_SIZE, X.shape[2])

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4)
        ]

        history = model.fit(
            X_train_f, y_train_f,
            validation_data=(X_val_f, y_val_f),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )

        val_loss = min(history.history['val_loss'])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_history = history.history
            model.save(MODEL_SAVE_PATH)
            joblib.dump(history.history, '../models/lstm_history.joblib')
            print(f"Saved best model (val_loss={val_loss:.5f})")
    if best_history:
        plt.figure(figsize=(10, 5))
        plt.plot(best_history['loss'], label='Training Loss (Huber)')
        plt.plot(best_history['val_loss'], label='Validation Loss (Huber)')
        plt.title('LSTM Model Training History', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('../images/lstm_training_loss.png', dpi=300)
        print("\n[Visual] Training Loss curve saved as 'lstm_training_loss.png'")
    print("\n--- Evaluating on Test Set ---")

    final_model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    y_pred, y_true, years, countries = rolling_forecast(final_model, test_df, target_scaler)

    r2 = r2_score(y_true, y_pred)
    rmse= np.sqrt(mean_squared_error(y_true, y_pred))
    mae=mean_absolute_error(y_true,y_pred)
    wape = np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"WAPE: {wape*100:.2f}%")

    print("\n--- Calculating Feature Importance ---")

    X_test, y_test, _ = create_sequences(test_df, FEATURES, TARGET, WINDOW_SIZE)

    baseline_preds = final_model.predict(X_test, verbose=0).flatten()
    baseline_mae = mean_absolute_error(y_test, baseline_preds)

    feature_importance = {}
    print("Calculating permutation importance for each feature...")
    
    for i, feature_name in enumerate(FEATURES):
        X_test_permuted = X_test.copy()
        np.random.shuffle(X_test_permuted[:, :, i])
        

        permuted_preds = final_model.predict(X_test_permuted, verbose=0).flatten()
        permuted_mae = mean_absolute_error(y_test, permuted_preds)

        importance = permuted_mae - baseline_mae
        feature_importance[feature_name] = importance
        print(f"  {feature_name}: {importance:.4f}")

    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    feature_names = [f[0] for f in sorted_features]
    importance_values = [f[1] for f in sorted_features]

    plt.figure(figsize=(12, 6))
    colors = ['red' if val > 0 else 'gray' for val in importance_values]
    bars = plt.barh(range(len(feature_names)), importance_values, color=colors)
    plt.yticks(range(len(feature_names)), feature_names)
    plt.xlabel('Decrease in MAE (Feature Importance)', fontsize=12)
    plt.title('LSTM Model - Feature Importance (Permutation-based)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('../images/lstm_feature_importance.png', dpi=300)
    print("\n[Visual] Feature importance graph saved as 'lstm_feature_importance.png'")
    plt.show()

    results = pd.DataFrame({
        "Country": countries,
        "Year": years,
        "Actual": y_true,
        "Predicted": y_pred
    })

    sample = results['Country'].iloc[0]
    sample_df = results[results['Country'] == sample]

    plt.figure(figsize=(10,5))
    plt.plot(sample_df['Year'], sample_df['Actual'], label='Actual', marker='o')
    plt.plot(sample_df['Year'], sample_df['Predicted'], label='Predicted', marker='x')
    plt.title(f"TB Prediction: {sample}")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    train_lstm()
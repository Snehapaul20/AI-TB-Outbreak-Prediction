import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os

def run_anomaly_detection():
    train_path = '../data/preprocessed/train_scaled.csv'
    test_path = '../data/preprocessed/test_scaled.csv'
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    factors = ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
               'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco']
    target = 'TB_Incidence'
    xgb_model = XGBRegressor(
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=6, 
        random_state=42,
        objective='reg:squarederror'
    )
    
    print("Step 1: Training XGBoost for Anomaly Detection...")
    xgb_model.fit(train_df[factors], train_df[target])
    threshold = 0 
    for df_set, label in [(train_df, "Train"), (test_df, "Test")]:
        preds = xgb_model.predict(df_set[factors])
        df_set['XGB_Predicted'] = preds
        df_set['Residual'] = np.abs(df_set[target] - preds)
        
        if label == "Train":
            threshold = df_set['Residual'].mean() + (2 * df_set['Residual'].std())
        
        df_set['Is_Anomaly'] = (df_set['Residual'] > threshold).astype(int)
        print(f"{label} Anomalies Found: {df_set['Is_Anomaly'].sum()} (Threshold: {threshold:.4f})")
    final_features = ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
                      'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 
                      'Tobacco', 'Is_Anomaly', 'TB_Incidence_lag1']

    final_scaler_x = MinMaxScaler()
    train_df[final_features] = final_scaler_x.fit_transform(train_df[final_features])
    test_df[final_features] = final_scaler_x.transform(test_df[final_features])
    if not os.path.exists('../models'): os.makedirs('../models')
    train_df.to_csv('../data/preprocessed/train_final.csv', index=False)
    test_df.to_csv('../data/preprocessed/test_final.csv', index=False)
    
    joblib.dump(xgb_model, '../models/xgb_anomaly_detector.joblib')
    joblib.dump(final_scaler_x, '../models/scaler_lstm_11.joblib')

    print("\nSuccess: Saved 'train_final.csv', 'test_final.csv', and 'scaler_lstm_11.joblib'.")
    print("\n" + "="*30)
    print(" MODEL PERFORMANCE METRICS")
    print("="*30)

    for df_set, label in [(train_df, "Train"), (test_df, "Test")]:
        y_true = df_set[target]
        y_pred = df_set['XGB_Predicted']

        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        wape = (np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)) * 100

        print(f"\n[{label} Set Performance]:")
        print(f"  R² Score:  {r2:.4f}")
        print(f"  MAE:       {mae:.4f}")
        print(f"  RMSE:      {rmse:.4f}")
        print(f"  WAPE:      {wape:.2f}%")
    importances = pd.Series(xgb_model.feature_importances_, index=factors).sort_values(ascending=False)
    print("\nFeature Importance (Drivers):")
    print(importances)
    plt.figure(figsize=(10, 6))
    bars = plt.barh(importances.index, importances.values, color='skyblue', edgecolor='navy')

    plt.title('Feature Importance for TB Incidence Drivers (XGBoost)', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    for bar in bars:
        plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
                 f'{bar.get_width():.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('../images/feature_importance.png', dpi=300)
    print("Feature Importance plot saved as 'feature_importance.png'")

    plt.figure(figsize=(10, 8))
    sns.heatmap(train_df[factors + [target]].corr(), annot=True, cmap='RdBu_r', center=0)
    plt.title("Correlation Heatmap")
    plt.savefig('../images/correlation_heatmap_train.png', dpi=300)
    plt.show()
    plt.figure(figsize=(6,4))
    sns.histplot(train_df['Residual'], bins=20, kde=True, color='skyblue')
    plt.title("Residual Distribution")
    plt.xlabel("Residual")
    plt.savefig('../images/residual_distribution.png', dpi=300)
    plt.show()

    plt.figure(figsize=(6,4))
    sns.scatterplot(x=train_df['XGB_Predicted'], y=train_df['Residual'])
    plt.axhline(0, color='red', linestyle='--')
    plt.title("Residuals vs Predicted")
    plt.xlabel("Predicted TB Incidence")
    plt.ylabel("Residual")
    plt.savefig('../images/residuals_vs_predicted.png', dpi=300)
    plt.show()

    plt.figure(figsize=(8,5))
    sns.scatterplot(x=train_df['TB_Incidence_lag1'], y=train_df[target],
                    hue=train_df['Is_Anomaly'], palette={0:'blue', 1:'red'})
    plt.title("Anomaly Detection: TB Incidence")
    plt.xlabel("TB Incidence (lag1)")
    plt.ylabel("TB Incidence")
    plt.savefig('../images/anomaly_detection.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    run_anomaly_detection()
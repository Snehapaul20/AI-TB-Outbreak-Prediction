import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

def split_and_scale():
    df = pd.read_csv('../data/preprocessed/engineered_data.csv')
    features = [col for col in df.columns if 'lag' in col or 'Trend' in col] + \
               ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
                'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco']
    target = 'TB_Incidence'
    train_df = df[df['Year'] <= 2018].copy()
    test_df = df[df['Year'] > 2018].copy()
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    train_df[features] = scaler_x.fit_transform(train_df[features])
    test_df[features] = scaler_x.transform(test_df[features])
    train_df[[target]] = scaler_y.fit_transform(train_df[[target]])
    test_df[[target]] = scaler_y.transform(test_df[[target]])
    train_df.to_csv('../data/preprocessed/train_scaled.csv', index=False)
    test_df.to_csv('../data/preprocessed/test_scaled.csv', index=False)
    joblib.dump(scaler_x, '../models/scaler_x.joblib')
    joblib.dump(scaler_y, '../models/scaler_y.joblib')
    print("Splitting and Scaling Complete.")
    print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")
    print("Scalers saved for dashboard use.")

if __name__ == "__main__":
    split_and_scale()
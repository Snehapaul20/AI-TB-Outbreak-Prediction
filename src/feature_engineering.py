import pandas as pd

def engineer_features():
    df = pd.read_csv('../data/preprocessed/cleaned_master_data.csv')
    df = df.sort_values(['Country', 'Year'])

    features = ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
                'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco']
    target = 'TB_Incidence'
    for col in features:
        df[f'{col}_lag1'] = df.groupby('Country')[col].shift(1)
        df[f'{col}_lag2'] = df.groupby('Country')[col].shift(2)
    df[f'{target}_lag1'] = df.groupby('Country')[target].shift(1)
    df[f'{target}_lag2'] = df.groupby('Country')[target].shift(2)
    df['TB_Trend'] = df.groupby('Country')[target].diff()
    df_engineered = df.dropna()
    df_engineered.to_csv('../data/preprocessed/engineered_data.csv', index=False)
    print("Feature Engineering Complete.")
    print(f"Original shape: {df.shape}, Engineered shape: {df_engineered.shape}")
    print("File saved as 'engineered_data.csv'")
if __name__ == "__main__":
    engineer_features()
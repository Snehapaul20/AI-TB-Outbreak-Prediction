import pandas as pd
import numpy as np
import re

from preprocessing import clean_value
def preprocess():
    files={
        "../data/external/health_expenditure.csv":"Health_Expenditure",
        "../data/external/hospital_beds.csv":"Hospital_Beds",
        "../data/external/physicians.csv":"Physicians",
        "../data/external/Urban_population.csv":"Urban_Population"
    }
    data_frames = []
    for file, rename_col in files.items():
        df = pd.read_csv(file)
        val_col = df.columns[-1]
        df = df[['Country Name', 'Time', val_col]].rename(columns={
            'Country Name': 'Country',
            'Time': 'Year',
            val_col: rename_col
        })
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        df[rename_col] = df[rename_col].apply(clean_value)
        data_frames.append(df)
    master_df = data_frames[0]
    for next_df in data_frames[1:]:
        master_df = pd.merge(master_df, next_df, on=['Country', 'Year'], how='outer')
    master_df = master_df[(master_df['Year'] >= 2015) & (master_df['Year'] <= 2025)]
    master_df = master_df.sort_values(['Country', 'Year'])
    cols_to_fix = master_df.columns.difference(['Country', 'Year'])
    print("Missing values before interpolation:\n", master_df.isna().sum())
    master_df[cols_to_fix] = master_df.groupby('Country')[cols_to_fix].transform(
        lambda x: x.interpolate(method='linear', limit_direction='both')
    )
    print("Missing values after interpolation:\n", master_df.isna().sum())
    master_df.to_csv('../data/external/resource_merged.csv', index=False)
if __name__ == "__main__":
    preprocess()
import pandas as pd
import numpy as np
import re

def clean_value(val):
    if pd.isna(val) or val == '..':
        return np.nan
    val = str(val).strip()
    if val.startswith('<'):
        val = val.replace('<', '')
    match = re.search(r"[-+]?\d*\.\d+|\d+", val)
    return float(match.group()) if match else np.nan
def preprocess_data():
    long_files = {
        '../data/raw/Alcohol_consumption.csv': 'Alcohol',
        '../data/raw/GDP_per_capita.csv': 'GDP_Per_Capita',
        '../data/raw/PM2.5.csv': 'PM2_5',
        '../data/raw/Tobacco_consumption.csv': 'Tobacco',
    }
    data_frames = []
    for file, rename_col in long_files.items():
        df = pd.read_csv(file)
        val_col = df.columns[-1]
        df = df[['Country Name', 'Time', val_col]].rename(columns={
            'Country Name': 'Country',
            'Time': 'Year',
            val_col: rename_col
        })
        df[rename_col] = df[rename_col].apply(clean_value)
        data_frames.append(df)
    tb_df = pd.read_csv('../data/raw/TBincidence.csv')
    tb_df = tb_df.rename(columns={'Value': 'TB_Incidence'})
    tb_df['TB_Incidence'] = tb_df['TB_Incidence'].apply(clean_value)
    data_frames.append(tb_df)

    wide_files = {
        '../data/raw/BMIunderweight.csv': 'BMI_Underweight',
        '../data/raw/HIVPrevalance.csv': 'HIV_Prevalence',
        '../data/raw/Householdpollutants.csv': 'Household_Pollutants'
    }

    for file, rename_col in wide_files.items():
        df = pd.read_csv(file)
        id_vars = ['Period']
        year_cols = [c for c in df.columns if c.isdigit()]
        df_long = df.melt(id_vars=id_vars, value_vars=year_cols, 
                          var_name='Year', value_name=rename_col)
        df_long = df_long.rename(columns={'Period': 'Country'})
        df_long[rename_col] = df_long[rename_col].apply(clean_value)
        df_long['Year'] = df_long['Year'].astype(int)
        data_frames.append(df_long)
    pop_files = {
        '../data/raw/populationdensity.csv': 'Pop_Density',
        '../data/raw/Populationtotal.csv': 'Pop_Total'
    }

    for file, rename_col in pop_files.items():
        df = pd.read_csv(file)
        id_vars = ['Country Name']
        year_cols = [c for c in df.columns if c.isdigit()]
        df_long = df.melt(id_vars=id_vars, value_vars=year_cols, 
                          var_name='Year', value_name=rename_col)
        df_long = df_long.rename(columns={'Country Name': 'Country'})
        df_long[rename_col] = pd.to_numeric(df_long[rename_col], errors='coerce')
        df_long['Year'] = df_long['Year'].astype(int)
        data_frames.append(df_long)
    master_df = data_frames[0]
    for next_df in data_frames[1:]:
        master_df = pd.merge(master_df, next_df, on=['Country', 'Year'], how='outer')
    master_df = master_df[(master_df['Year'] >= 2000) & (master_df['Year'] <= 2025)]
    master_df = master_df.sort_values(['Country', 'Year'])
    cols_to_fix = master_df.columns.difference(['Country', 'Year'])
    master_df[cols_to_fix] = master_df.groupby('Country')[cols_to_fix].transform(
        lambda x: x.interpolate(method='linear', limit_direction='both')
    )
    print(master_df[master_df['Country']=='India'][['Year','TB_Incidence']])
    master_df = master_df.dropna(subset=['TB_Incidence'])
    master_df.to_csv('../data/preprocessed/cleaned_master_data.csv', index=False)
    print("Preprocessing Complete. File saved as 'cleaned_master_data.csv'")
    return master_df

if __name__ == "__main__":
    df = preprocess_data()
    print(df.head())
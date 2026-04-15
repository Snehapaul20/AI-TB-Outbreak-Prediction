import pandas as pd
import numpy as np

def load_resource_data(filepath='../data/external/resource_merged.csv'):
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print("Error: Merged resource file not found. Please run preprocessing first.")
        return None

def calculate_growth_metrics(df):
    """Calculates year-over-year growth for healthcare metrics."""
    metrics = ['Health_Expenditure', 'Hospital_Beds', 'Physicians', 'Urban_Population']
    df = df.sort_values(['Country', 'Year'])
    
    for metric in metrics:
        df[f'{metric}_Growth_%'] = (
            df.groupby('Country')[metric].pct_change() * 100
        ).round(2)
    
    return df

def identify_resource_gaps(df, bed_threshold=3.0, physician_threshold=2.5):
    df['Bed_Shortage'] = df['Hospital_Beds'] < bed_threshold
    df['Physician_Shortage'] = df['Physicians'] < physician_threshold
    df['Critical_Need'] = df['Bed_Shortage'] & df['Physician_Shortage']
    return df

def generate_planning_summary(df):
    latest_year = df['Year'].max()
    summary = df[df['Year'] == latest_year].copy()
    for col in ['Health_Expenditure', 'Hospital_Beds', 'Physicians']:
        summary[f'{col}_Score'] = (summary[col] - summary[col].min()) / (summary[col].max() - summary[col].min())
    summary['Resource_Score_Avg'] = summary[[c for c in summary.columns if 'Score' in c]].mean(axis=1)
    return summary.sort_values('Resource_Score_Avg')

def run_resource_planning():
    df = load_resource_data()
    if df is None: return
    print("Analyzing resource growth and gaps...")
    df = calculate_growth_metrics(df)
    df = identify_resource_gaps(df)
    planning_summary = generate_planning_summary(df)
    df.to_csv('../data/external/resource_analysis_full.csv', index=False)
    planning_summary.to_csv('../data/external/strategic_planning_summary.csv', index=False)
    
    print("--- Planning Analysis Complete ---")
    print(f"Latest Year Analyzed: {df['Year'].max()}")
    print(f"Countries with Critical Needs: {planning_summary['Critical_Need'].sum()}")
    print("Output saved to '../data/external/strategic_planning_summary.csv'")

    

if __name__ == "__main__":
    run_resource_planning()
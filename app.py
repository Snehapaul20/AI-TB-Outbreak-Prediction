import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="AI TB Early Warning System",
    layout="wide"
)

st.title("AI-Driven Tuberculosis Early Warning System")
@st.cache_resource
def load_models():
    lstm_model = tf.keras.models.load_model("models/tb_lstm_v5.keras")
    xgb_model = joblib.load("models/xgb_anomaly_detector.joblib")

    scaler_x = joblib.load("models/scaler_x.joblib")
    scaler_y = joblib.load("models/scaler_y.joblib")

    lstm_feat_scaler = joblib.load("models/feature_scaler.pkl")
    lstm_target_scaler = joblib.load("models/target_scaler.pkl")

    return lstm_model, xgb_model, scaler_x, scaler_y, lstm_feat_scaler, lstm_target_scaler

(lstm_model, xgb_model, scaler_x, scaler_y,
 lstm_feat_scaler, lstm_target_scaler) = load_models()
@st.cache_data
def load_data():
    return pd.read_csv("data/preprocessed/engineered_data.csv")

df = load_data()
st.sidebar.header("Global Filters")
country = st.sidebar.selectbox("Select Country", sorted(df["Country"].unique()))
country_df = df[df["Country"] == country]


st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Navigate to",
    ["Global Overview", "Risk Factor Analysis", "AI Scenario Simulation", "Healthcare Planning"]
)
st.sidebar.header("Performance Metrics")
st.sidebar.write("**LSTM Model Performance:**")
st.sidebar.write("R2 Score: 0.9618 | MAE: 18.0137")
st.sidebar.write("**XGBoost Model Performance:**")
st.sidebar.write("R2 Score: 0.7418 | MAE: 0.0266")
if page == "Global Overview":

    st.subheader(f"TB Trend - {country}")
    historical_df = country_df[country_df["Year"] <= 2025]

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=historical_df["Year"], y=historical_df["TB_Incidence"],
                                   mode="lines+markers", name="TB Incidence", line=dict(color="blue")))
    fig_trend.update_layout(xaxis_title="Year", yaxis_title="TB Incidence", template="plotly_white")
    st.plotly_chart(fig_trend, use_container_width=True)
    st.subheader("Global TB Incidence Map")
    map_fig = px.choropleth(df, locations="Country", locationmode="country names",
                            color="TB_Incidence", hover_name="Country", color_continuous_scale="Reds")
    st.plotly_chart(map_fig, use_container_width=True)
elif page == "Risk Factor Analysis":
    st.subheader(f"Risk Factor Analysis - {country}")
    factors = ["GDP_Per_Capita", "PM2_5", "HIV_Prevalence", "Alcohol", 
               "Tobacco", "Pop_Density", "BMI_Underweight", "Household_Pollutants"]
    
    st.write("### Impact of Factors on TB Incidence")
    corr_values = [country_df[f].corr(country_df["TB_Incidence"]) for f in factors]
    impact_df = pd.DataFrame({"Factor": factors, "Impact_on_TB": corr_values})
    
    impact_fig = px.bar(impact_df, x="Factor", y="Impact_on_TB", color="Impact_on_TB",
                        color_continuous_scale="RdBu", range_y=[-1,1])
    st.plotly_chart(impact_fig, use_container_width=True)

    st.write("### Factor vs TB Incidence")
    selected_factor = st.selectbox("Select Factor", factors)
    scatter_fig = px.scatter(country_df, x=selected_factor, y="TB_Incidence", color="Year",
                             trendline="ols", title=f"{selected_factor} vs TB Incidence")
    st.plotly_chart(scatter_fig, use_container_width=True)
elif page == "AI Scenario Simulation":
    st.subheader("Interactive AI Forecasting Scenario")
    last_rows = country_df.tail(3).copy()
    
    if len(last_rows) < 3:
        st.warning("Insufficient historical data for this country.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            gdp = st.slider("GDP per Capita", 500, 60000, int(last_rows["GDP_Per_Capita"].iloc[-1]))
            pm = st.slider("PM2.5 Levels", 5, 150, int(last_rows["PM2_5"].iloc[-1]))
        with c2:
            hiv = st.slider("HIV Prevalence (%)", 0.0, 20.0, float(last_rows["HIV_Prevalence"].iloc[-1]))
            alcohol = st.slider("Alcohol Consumption", 0.0, 20.0, float(last_rows["Alcohol"].iloc[-1]))
        with c3:
            tobacco = st.slider("Tobacco Usage (%)", 0.0, 50.0, float(last_rows["Tobacco"].iloc[-1]))
            bmi = st.slider("BMI Underweight (%)", 0.0, 50.0, float(last_rows["BMI_Underweight"].iloc[-1]))

        c4, c5 = st.columns(2)
        with c4:
            pop_density = st.slider("Pop Density", 1, 5000, int(last_rows["Pop_Density"].iloc[-1]))
        with c5:
            household = st.slider("Household Pollutants", 0.0, 100.0, float(last_rows["Household_Pollutants"].iloc[-1]))

        if st.button("Generate AI Prediction", type="primary"):
            sim_year = int(last_rows["Year"].iloc[-1] + 1)
            pop_total = last_rows["Pop_Total"].iloc[-1]
            xgb_factors = ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence', 
                           'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco']
            
            xgb_input_data = {
                "Alcohol": alcohol, "BMI_Underweight": bmi, "GDP_Per_Capita": gdp,
                "HIV_Prevalence": hiv, "Household_Pollutants": household, "PM2_5": pm,
                "Pop_Density": pop_density, "Pop_Total": pop_total, "Tobacco": tobacco
            }

            all_scaler_features = scaler_x.feature_names_in_
            xgb_full_input = {feat: xgb_input_data.get(feat, last_rows[feat].iloc[-1]) for feat in all_scaler_features}

            xgb_df = pd.DataFrame([xgb_full_input])[all_scaler_features]
            xgb_scaled = scaler_x.transform(xgb_df)
            xgb_raw_pred = xgb_model.predict(pd.DataFrame(xgb_scaled, columns=all_scaler_features)[xgb_factors])
            final_xgb_pred = scaler_y.inverse_transform(xgb_raw_pred.reshape(-1, 1))[0][0]
            lstm_factors = ['Alcohol', 'BMI_Underweight', 'GDP_Per_Capita', 'HIV_Prevalence',
                            'Household_Pollutants', 'PM2_5', 'Pop_Density', 'Pop_Total', 'Tobacco', 'Year']

            hist_seq = last_rows[lstm_factors].copy()
            hist_seq.iloc[-1] = [alcohol, bmi, gdp, hiv, household, pm, pop_density, pop_total, tobacco, sim_year]
            
            lstm_scaled_in = lstm_feat_scaler.transform(hist_seq)
            lstm_final_in = lstm_scaled_in.reshape(1, 3, 10)
            lstm_raw_out = lstm_model.predict(lstm_final_in, verbose=0)
            final_lstm_pred = lstm_target_scaler.inverse_transform(lstm_raw_out)[0][0]
            final_pred = (final_xgb_pred + final_lstm_pred) / 2
            last_actual = last_rows["TB_Incidence"].iloc[-1]
            delta = final_pred - last_actual

            st.divider()
            res1, res2 = st.columns(2)
            res1.metric("Hybrid Simulated Incidence", f"{final_pred:.2f}", delta=f"{delta:.2f}", delta_color="inverse")
            
            status = "Warning: Increasing Trend" if final_pred > last_actual else "Trend: Stabilizing"
            res2.subheader(status)

            with st.expander("Diagnostic: Model Breakdown"):
                st.write(f"**XGBoost (Socio-Economic):** {final_xgb_pred:.2f}")
                st.write(f"**LSTM (Temporal Trend):** {final_lstm_pred:.2f}")

elif page == "Healthcare Planning":
    st.subheader(f"Healthcare Resource Planning & Capacity - {country}")
    
    @st.cache_data
    def load_resource_data():
        return pd.read_csv("data/external/resource_merged.csv")
    
    res_df = load_resource_data()
    res_df['Year'] = pd.to_numeric(res_df['Year'], errors='coerce')
    country_res = res_df[res_df["Country"] == country].sort_values("Year", ascending=False)

    if country_res.empty:
        st.warning(f"No specific resource data found for {country}. Using estimated benchmarks.")
        current_beds, current_phys, current_exp = 0.0, 0.0, 0.0
    else:
        latest_data_dict = country_res.iloc[0].to_dict()
        
        current_beds = float(latest_data_dict.get("Hospital_Beds", 0))
        current_phys = float(latest_data_dict.get("Physicians", 0))
        current_exp = float(latest_data_dict.get("Health_Expenditure", 0))

    if country_df.empty:
        latest_tb = 0
    else:
        latest_tb = country_df["TB_Incidence"].values[-1]
    req_physicians = (latest_tb / 100) * 0.5 
    req_beds = (latest_tb / 100) * 1.2

    st.markdown("### Resource Gap Analysis")
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    
    with metric_col1:
        st.metric("Current Physicians", f"{current_phys:.2f}", 
                  help="Physicians per 1,000 people",
                  delta=f"{current_phys - req_physicians:.2f} vs Req",
                  delta_color="normal" if current_phys >= req_physicians else "inverse")
        
    with metric_col2:
        st.metric("Hospital Beds", f"{current_beds:.2f}", 
                  help="Beds per 1,000 people",
                  delta=f"{current_beds - req_beds:.2f} vs Req",
                  delta_color="normal" if current_beds >= req_beds else "inverse")

    with metric_col3:
        st.metric("Health Expenditure", f"{current_exp:.1f}%", help="% of GDP")

    if not country_res.empty:
        st.divider()
        st.write("### Infrastructure Trend (Recent Years)")
        
        chart_data = country_res.sort_values("Year")
        
        res_trend_fig = go.Figure()
        res_trend_fig.add_trace(go.Scatter(x=chart_data["Year"], y=chart_data["Hospital_Beds"],
                                         name="Hospital Beds", line=dict(color="green", width=3)))
        res_trend_fig.add_trace(go.Scatter(x=chart_data["Year"], y=chart_data["Physicians"],
                                         name="Physicians", line=dict(color="orange", width=3)))

        res_trend_fig.update_layout(xaxis_title="Year", yaxis_title="Rate per 1,000",
                                  template="plotly_white", hovermode="x unified",
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(res_trend_fig, use_container_width=True)

    st.subheader("Strategic Recommendations")
    if current_beds < req_beds:
        st.error(f"🚨 **Capacity Shortage:** Current bed density ({current_beds:.2f}) is below the required level ({req_beds:.2f}) to manage the TB burden effectively.")
    else:
        st.success("✅ **Capacity Adequate:** Infrastructure meets or exceeds estimated TB care requirements.")
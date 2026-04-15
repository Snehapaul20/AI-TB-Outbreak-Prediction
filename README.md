# AI-Driven Public Health Outbreak Early Warning & Resource Planning System

This project is an AI-powered system designed to predict disease outbreaks (focused on Tuberculosis) and assist in public health resource planning. It leverages historical global health data and machine learning models to forecast future incidence trends and translate them into actionable insights such as hospital resource requirements.

## Overview

AI-Driven Public Health System is a machine learning-powered platform designed to forecast TB outbreaks and optimize healthcare resource allocation.

This project combines:

- A hybrid ML pipeline for outbreak prediction (XGBoost + LSTM)
- An interactive Streamlit dashboard for visualization
- A scenario simulation module for real-time predictive analysis
- A data-driven resource planning system for decision support

## Problem Statement

Traditional public health systems are reactive and rely on delayed reporting, which leads to:

- Late detection of disease outbreaks  
- Inefficient healthcare resource allocation  
- Increased burden on healthcare systems
- Limited ability for proactive policy intervention

## Solution

This project introduces a proactive AI-based framework that enables:

- Early detection of TB outbreak trends  
- Accurate time-series forecasting (1–3 years ahead)  
- Identification of high-risk regions  
- Intelligent healthcare resource planning

## Project Status

- Academic evaluation in progress
- Core implementation completed
- Dashboard and simulation modules functional

## Project Evolution

This project was developed as a final-year capstone project.

### Initial Scope
- Focused on TB prediction using ML models
- Basic preprocessing and model training

### Improvements made

- Designed a hybrid model (XGBoost + LSTM)  
- Implemented time-series forecasting pipeline
- Added anomaly detection system  
- Built a resource planning module 
- Developed a full interactive dashboard using Streamlit
- Created a scenario simulation module for real-time predictions

## Dataset

The system uses multi-dimensional global datasets, including:

- Environmental factors (PM2.5, pollutants)
- Socio-economic indicators (GDP, population density)
- Health-related data (HIV prevalence, BMI, tobacco usage, alcohol usage)

Data sources:
- WHO  
- World Bank  

## Features

### Dashboard

- Country-wise TB Trend Visualization
- Global Heatmap

### Risk Factor Analysis
- Provides insights into how key socio-economic and environmental factors influence TB incidence
- Identifies correlations between risk factors and disease trends using data-driven analysis
- Visualizes factor vs TB incidence relationships through interactive graphs
- 
### Scenario Simulation

- User-controlled input sliders  
- Real-time TB prediction  
- Hybrid model output  
- Comparative analysis  
### Resource Planning

- Hospital bed requirement estimation  
- Physician requirement prediction  
- Budget estimation  
- Resource gap analysis  

## Machine Learning Pipeline

### Preprocessing

- Missing value handling (interpolation)  
- Data cleaning and normalization  
- Feature scaling  

### Feature Engineering

- Lag features (time dependency)  
- Trend-based features  
- Temporal sequence creation  

### Model Training

- XGBoost → Feature interaction + anomaly detection  
- LSTM → Time-series forecasting  

### Hybrid Prediction

- Combined output from XGBoost and LSTM  
- Improved accuracy and stability  

## Tech Stack

- **Language:** Python  
- **Libraries:** Pandas, NumPy, Scikit-learn  
- **ML Models:** XGBoost  
- **Deep Learning:** TensorFlow, Keras (LSTM)  
- **Visualization:** Matplotlib, Plotly  
- **Frontend:** Streamlit  
- **Model Storage:** Joblib, Keras  

## Model Performance

### XGBoost
R-squared Score: 0.74
Mean Absolute Error: 0.0247

### LSTM Model
R-squared Score: 0.96
Mean Absolute Error: 15.6506

# FreshRetail Supply Chain Analytics

## Overview

FreshRetail Supply Chain Analytics is a retail demand-forecasting project designed to help stores plan daily inventory and reduce stockout risk. It combines historical sales, stock availability, promotions, calendar signals, and weather data to estimate product-level latent demand and translate that estimate into a practical safety-stock recommendation.

## Data and analysis

The training dataset contains 4.5 million records and 19 fields. Its key dimensions cover stores, products, product categories, and cities; the operational signals include sales, selling hours, stock-status measures, discounts, holiday/activity flags, and weather variables. The notebook workflow covers data cleaning, exploratory analysis, SQL-based sales and stockout analysis, feature engineering, and model training.


## Application

The Streamlit application lets users choose a store, a future date, and up to ten products. Users can simulate discounts, holidays, and weather conditions. For each product, it displays predicted latent demand, an uncertainty range based on RMSE, and a safety-stock recommendation rounded up to a whole unit. It also includes a placeholder for embedding a Power BI dashboard for historical and network-wide reporting.

## Value

By bringing exploratory analysis, forecasting, and a lightweight decision interface together, the project supports more consistent replenishment decisions. Its primary use case is helping retail teams balance availability against excess inventory at the store-product level.

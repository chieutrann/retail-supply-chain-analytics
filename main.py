import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import json
import streamlit.components.v1 as components

# --- Page Config ---
st.set_page_config(
    page_title="FreshRetail Demand", 
    page_icon=":material/analytics:", 
    layout="wide"
)

# --- Load Data & Model Metadata ---
@st.cache_resource
def load_system_assets():
    try:
        # Read the JSON metadata file
        with open("./models/model_metadata.json", "r") as f:
            model_metadata = json.load(f)
            
        # Extract model path and nested metrics
        model_path = model_metadata.get("model_path", "./models/xgboost_demand_model.pkl")
        
        # Safely extract the RMSE from inside the "metrics" dictionary
        metrics = model_metadata.get("metrics", {})
        rmse = float(metrics.get("rmse", 2.0))
        
        # Load the model
        model = joblib.load(model_path)
        return model, rmse
        
    except FileNotFoundError as e:
        # Graceful fallback if you haven't generated the JSON yet
        st.warning("⚠️ `models/model_metadata.json` not found. Using default error margin.")
        try:
            fallback_model = joblib.load("./models/xgboost_demand_model.pkl")
            return fallback_model, 2.0
        except Exception:
            st.error("Model file not found. Please check paths.")
            st.stop()
    except Exception as e:
        st.error(f"Error reading JSON or loading model: {e}")
        st.stop()

@st.cache_data
def get_dropdown_options():
    try:
        df = pd.read_parquet("./data/train.parquet")
        stores = sorted(df["store_id"].unique().tolist())
        products = sorted(df["product_id"].unique().tolist())
        return stores, products
    except Exception:
        # Fallback for testing if parquet isn't loaded
        return [1, 2, 3], [1001, 1002, 1003, 1004, 1005]

@st.cache_data
def convert_df_to_csv(df):
    # Important: Cache the conversion to prevent computation on every rerun
    return df.to_csv(index=False).encode('utf-8')

model, model_rmse = load_system_assets()
store_options, product_options = get_dropdown_options()

# ==========================================
# SIDEBAR: NAVIGATION & CONTROLS
# ==========================================
with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to", 
        ["🥬 Demand Forecaster", ":material/monitoring: Power BI Dashboard"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Only show the forecasting controls if we are on the forecaster page
    if page == "🥬 Demand Forecaster":
        st.header("🛒 Core Settings")
        store_id = st.selectbox("Store ID", options=store_options)
        
        min_date = datetime.date.today() + datetime.timedelta(days=1)
        target_date = st.date_input("Target Date", value=min_date, min_value=min_date)
        
        product_ids = st.multiselect(
            "Select Products (Max 10)", 
            options=product_options, 
            default=[product_options[0]] if product_options else [],
            max_selections=10
        )
        
        st.divider()
        
        st.header("🌤️ Environment Overrides")
        discount = st.slider("Discount (%)", 0.0, 1.0, 0.0, step=0.05, format="%.2f")
        is_holiday = st.toggle("Public Holiday?", value=False)
        holiday_flag = 1 if is_holiday else 0
        
        with st.expander("Advanced Weather Settings", expanded=False):
            avg_temperature = st.number_input("Avg Temp (°C)", value=15.0, step=1.0)
            precpt = st.number_input("Precipitation (mm)", value=0.0, step=1.0)
            avg_humidity = st.slider("Avg Humidity (%)", 0, 100, 60, step=1)
            avg_wind_level = st.number_input("Avg Wind Level", value=10.0, step=1.0)
            st.caption("💡 **Note:** Safety Stock is rounded up. In a scenario with intermittent data, missing a fractional demand can lead to lost sales, so we bias toward availability.")

# ==========================================
# PAGE 1: DEMAND FORECASTER
# ==========================================
if page == "🥬 Demand Forecaster":
    st.title("🥬 FreshRetail Demand Forecaster")
    st.markdown("Simulate and predict localized latent demand to optimize your daily safety stock.")

    if not product_ids:
        st.info("👈 Please select at least one product from the sidebar to generate a forecast.")
    else:
        # --- Feature Engineering ---
        day_of_week = target_date.weekday()
        month = target_date.month
        weekend = 1 if day_of_week >= 5 else 0

        # --- Prediction Logic ---
        batch_inputs = []
        for pid in sorted(product_ids):
            batch_inputs.append({
                "store_id": store_id,
                "product_id": pid,
                "day_of_week": day_of_week,
                "Month": month,
                "Weekend": weekend,
                "discount": discount,
                "holiday_flag": holiday_flag,
                "precpt": precpt,
                "avg_temperature": avg_temperature,
                "avg_humidity": avg_humidity,
                "avg_wind_level": avg_wind_level
            })
        
        input_data = pd.DataFrame(batch_inputs)
        raw_preds = model.predict(input_data)
        
        results = []
        for pid, raw_pred in zip(sorted(product_ids), raw_preds):
            latent_demand = float(np.maximum(0, raw_pred))
            recommended_stock = int(np.ceil(latent_demand))
            
            # Use dynamic RMSE for Confidence Intervals
            lower_bound = max(0, latent_demand - model_rmse)
            upper_bound = latent_demand + model_rmse
            
            results.append({
                "Product ID": str(pid),
                "Latent Demand": latent_demand,
                "Expected Range": f"{lower_bound:.1f} - {upper_bound:.1f}",
                "Safety Stock": recommended_stock
            })
            
        results_df = pd.DataFrame(results)

        # --- Dashboard: Top Level KPIs ---
        st.divider()
        kpi1, kpi2, kpi3 = st.columns(3)
        
        total_stock = results_df["Safety Stock"].sum()
        highest_demand_prod = results_df.loc[results_df["Latent Demand"].idxmax(), "Product ID"]
        avg_demand = results_df["Latent Demand"].mean()
        
        kpi1.metric("Total Safety Stock", f"{total_stock} units", help="Sum of all recommended stock for selected items.")
        kpi2.metric("Highest Demand Item", f"ID: {highest_demand_prod}")
        kpi3.metric("Average Latent Demand", f"{avg_demand:.2f} units")

        # --- Dashboard: Visuals & Tables ---
        col_chart, col_table = st.columns([1, 1.2])
        
        with col_chart:
            st.subheader(":material/analytics: Demand vs Stock")
            chart_data = results_df.set_index("Product ID")[["Latent Demand", "Safety Stock"]]
            st.bar_chart(chart_data)

        with col_table:
            st.subheader(":material/category: Itemized Forecast")
            
            max_stock = int(results_df["Safety Stock"].max()) if not results_df.empty else 10
            
            st.dataframe(
                results_df,
                column_config={
                    "Product ID": st.column_config.TextColumn("Product ID", width="small"),
                    "Latent Demand": st.column_config.NumberColumn(
                        "Latent Demand",
                        help="Raw mathematical expectation",
                        format="%.2f 📦"
                    ),
                    "Expected Range": st.column_config.TextColumn(
                        "Expected Range (± RMSE)",
                        help=f"Based on historical model error (RMSE: {model_rmse:.2f})"
                    ),
                    "Safety Stock": st.column_config.ProgressColumn(
                        "Safety Stock",
                        help="Recommended physical inventory (rounded up)",
                        format="%d",
                        min_value=0,
                        max_value=max_stock
                    )
                },
                hide_index=True,
                use_container_width=True
            )

        st.caption("💡 **Note:** Safety Stock is rounded up. In a scenario with intermittent data, missing a fractional demand can lead to lost sales, so we bias toward availability.")


# ==========================================
# PAGE 2: POWER BI DASHBOARD
# ==========================================
elif page == ":material/monitoring: Power BI Dashboard":
    st.title(":material/monitoring: FreshRetail Business Intelligence")
    st.markdown("Historical performance and network-wide analytics.")
    
    power_bi_url = "YOUR_POWER_BI_EMBED_URL_HERE"
    
    if power_bi_url != "YOUR_POWER_BI_EMBED_URL_HERE":
        components.iframe(
            src=power_bi_url, 
            width=1000, 
            height=800, 
            scrolling=True
        )
    else:
        st.warning("⚠️ Please paste your Power BI Embed URL into the code (`power_bi_url` variable) to view the dashboard.")
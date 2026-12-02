import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "house_data.csv"
RESULTS_PATH = BASE_DIR / "model_results.csv"
INFO_PATH = BASE_DIR / "project_info.json"

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(42,94,150,.12), rgba(42,160,145,.10));
        border: 1px solid rgba(120,140,160,.22);
        padding: 14px 16px; border-radius: 14px;
    }
    .hero {
        padding: 1.3rem 1.4rem; border-radius: 18px;
        background: linear-gradient(120deg, #12345a, #176b87);
        color: white; margin-bottom: 1rem;
    }
    .hero h1 {color:white; margin:0 0 .3rem 0;}
    .hero p {color:#e7f4ff; margin:0;}
    .small-note {font-size:.85rem; opacity:.8;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model(data):
    # Rebuild the Random Forest pipeline from the included CSV so no large
    # pickle file needs to be uploaded to GitHub.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.ensemble import RandomForestRegressor

    X = data.drop("price", axis=1)
    y = data["price"]
    numeric_features = ["area_sqft", "bedrooms", "bathrooms", "house_age", "parking"]
    categorical_features = ["location"]
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])
    pipeline.fit(X, y)
    return pipeline

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_results():
    return pd.read_csv(RESULTS_PATH)

@st.cache_data
def load_info():
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

required = [DATA_PATH, RESULTS_PATH, INFO_PATH]
missing = [p.name for p in required if not p.exists()]
if missing:
    st.error("Project files missing: " + ", ".join(missing))
    st.stop()

df = load_data()
model = train_model(df)
results = load_results()
info = load_info()

def money(value):
    return "₹" + format(float(value), ",.0f")

st.sidebar.title("🏠 House Price AI")
st.sidebar.caption("Tamil Nadu • Machine Learning Demo")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Price Prediction", "Data Analysis", "Model Performance", "Dataset Explorer", "About Project"],
)
st.sidebar.divider()
st.sidebar.caption("Demo model trained on synthetic sample data.")

if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1>House Price Prediction Dashboard</h1>
      <p>Explore housing data, compare machine-learning models and estimate a sample house price.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Locations", str(df["location"].nunique()))
    c3.metric("Selected model", info.get("Best Model", "Random Forest"))
    c4.metric("Test R² score", f'{info.get("R2 Score", 0):.2f}%')

    st.subheader("Explore the dataset")
    left, right = st.columns([1.25, 1])
    with left:
        loc_avg = df.groupby("location", as_index=False)["price"].mean().sort_values("price", ascending=False)
        fig = px.bar(loc_avg, x="location", y="price", color="location",
                     title="Average sample price by location",
                     labels={"location": "Location", "price": "Average price (₹)"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(df, x="price", nbins=35, title="Sample house-price distribution",
                           labels={"price": "Price (₹)"})
        st.plotly_chart(fig, use_container_width=True)

    st.info("Important: This project dataset is synthetically generated for academic demonstration. Predictions are not verified market valuations.")

elif page == "Price Prediction":
    st.title("🏡 Estimate a House Price")
    st.write("Enter property details and run the saved Random Forest model.")
    locations = sorted(df["location"].dropna().unique().tolist())
    with st.form("prediction_form"):
        a, b = st.columns(2)
        with a:
            location = st.selectbox("Location", locations, index=locations.index("Trichy") if "Trichy" in locations else 0)
            area = st.number_input("Built-up area (sqft)", min_value=300, max_value=10000, value=1500, step=50)
            bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
        with b:
            bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6], index=1)
            house_age = st.number_input("House age (years)", min_value=0, max_value=100, value=5, step=1)
            parking = st.selectbox("Parking spaces", [0, 1, 2, 3, 4], index=1)
        submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "location": location,
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "house_age": house_age,
            "parking": parking,
        }])
        prediction = float(model.predict(input_df)[0])
        st.success("Prediction generated")
        st.metric("Estimated sample price", money(prediction))
        st.caption("This is a model estimate based on synthetic training data, not a real property appraisal.")
        with st.expander("See submitted property details"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

elif page == "Data Analysis":
    st.title("📊 Data Analysis")
    st.write("Explore relationships and patterns in the sample dataset.")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(df, x="area_sqft", y="price", color="location",
                         hover_data=["bedrooms", "bathrooms", "house_age"],
                         title="Area vs sample price",
                         labels={"area_sqft": "Area (sqft)", "price": "Price (₹)"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        loc_avg = df.groupby("location", as_index=False)["price"].mean().sort_values("price", ascending=False)
        fig = px.bar(loc_avg, x="location", y="price", color="location",
                     title="Average price by location",
                     labels={"location": "Location", "price": "Average price (₹)"})
        st.plotly_chart(fig, use_container_width=True)

    numeric = df.select_dtypes(include=np.number)
    col3, col4 = st.columns(2)
    with col3:
        fig = px.histogram(df, x="price", nbins=40, title="Price distribution",
                           labels={"price": "Price (₹)"})
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        corr = numeric.corr().reset_index().melt(id_vars="index", var_name="feature", value_name="correlation")
        fig = px.imshow(numeric.corr(), text_auto=".2f", aspect="auto",
                        title="Numeric feature correlation", color_continuous_scale="RdBu_r")
        st.plotly_chart(fig, use_container_width=True)

elif page == "Model Performance":
    st.title("🤖 Model Performance")
    st.write("Comparison metrics from the supplied training run.")
    st.dataframe(results, use_container_width=True, hide_index=True)
    fig = px.bar(results, x="Model", y="R2 Score (%)", color="Model",
                 text="R2 Score (%)", title="R² score comparison")
    st.plotly_chart(fig, use_container_width=True)
    best = results.sort_values("R2 Score (%)", ascending=False).iloc[0]
    st.metric("Highest R² in supplied results", f'{best["R2 Score (%)"]:.2f}%', str(best["Model"]))
    st.warning("These scores are from a synthetic demo dataset and should not be presented as real-world property-price accuracy.")

elif page == "Dataset Explorer":
    st.title("🗂️ Dataset Explorer")
    st.write(f"{len(df):,} sample records • {len(df.columns)} columns")
    locations = sorted(df["location"].dropna().unique().tolist())
    selected = st.multiselect("Filter by location", locations, default=locations)
    min_area, max_area = int(df["area_sqft"].min()), int(df["area_sqft"].max())
    area_range = st.slider("Area range (sqft)", min_area, max_area, (min_area, max_area))
    filtered = df[
        df["location"].isin(selected)
        & df["area_sqft"].between(area_range[0], area_range[1])
    ]
    st.caption(f"Showing {len(filtered):,} matching records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_house_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

elif page == "About Project":
    st.title("ℹ️ About the Project")
    st.markdown("""
    **Project:** House Price Prediction  
    **Type:** Machine Learning academic demonstration  
    **Best model in supplied run:** Random Forest  
    **Libraries:** Python, Pandas, NumPy, Scikit-learn, Plotly and Streamlit

    **Input features:** location, area (sqft), bedrooms, bathrooms, house age and parking.

    **Workflow:** dataset preparation → data exploration → model training → model comparison → prediction → dashboard.
    """)
    st.subheader("Project files")
    for filename in ["app.py", "house_data.csv", "model_results.csv", "project_info.json", "requirements.txt", "README.md"]:
        st.write("• " + filename)
    st.warning("The supplied 5,000-row dataset is synthetic. For real-world use, replace it with verified transaction/listing data and retrain and validate the model.")

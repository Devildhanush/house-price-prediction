# House Price Prediction Dashboard

Mobile-friendly Streamlit dashboard for a machine-learning house-price demo.

## Pages
- Overview
- Price Prediction
- Data Analysis
- Model Performance
- Dataset Explorer
- About Project

## Files
The repository includes the Streamlit app, synthetic dataset, model comparison results, project metadata and dependencies. The app trains its Random Forest pipeline from `house_data.csv` at startup, so you do **not** need to upload the large `.pkl` model file to GitHub.

## Deploy on Streamlit Community Cloud
1. Upload all files in this folder to the root of a public GitHub repository.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Create an app using your repository, branch `main`, and main file `app.py`.
4. Deploy and open the generated URL on your phone.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important
The included 5,000-row dataset is synthetic demonstration data. Model scores and predictions are not verified real-estate market valuations. Replace it with reliable transaction/listing data and retrain/validate before real-world use.

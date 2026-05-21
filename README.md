# Predictive-Analytics-Using-Historical-

Install dependencies first:
bashpip install numpy pandas matplotlib scikit-learn
Run it:
bashpython predictive_forecasting.py

To swap datasets or models, just edit the last two lines:
pythonresults = run_pipeline(
    dataset_key = "users",         # sales | temperature | users | energy
    model_name  = "exp_smoothing", # linear | polynomial | exp_smoothing | moving_average
    horizon     = 12,
)

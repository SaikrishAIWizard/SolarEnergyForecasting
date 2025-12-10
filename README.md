# SolarEnergyForecasting

Description
-----------
SolarEnergyForecasting is a Django web application that provides short-term (15-minute interval) forecasts for DC and AC solar plant power using pre-trained LSTM models. The app includes a web UI for forecasting, model visualizations, and a quick test/prediction interface.

Features
--------
- Forecast UI: Predict DC/AC power for a short horizon using current measurements.
- Pre-trained LSTM models: Included under `firstapp/Models`.
- Model graphs: Visualize training/validation loss and model comparisons.
- Test/prediction endpoint: Run model predictions on dataset slices for quick checks.
- Authentication: Signup, login, and logout using Django forms.

Repository layout (relevant)
----------------------------
- `requirements.txt` — Python dependencies.
- `myproject/` — Django project (contains `manage.py`).
- `myproject/firstapp/` — Main app:
  - `views.py` — core endpoints and model/prediction logic.
  - `Dataset/SolarPlantData.csv` — sample dataset used by `train_model`.
  - `Models/` — artifact folder with:
    - `lstm_model_DC.h5`, `lstm_model_AC.h5`
    - `DC_scaler_var.save`, `AC_scaler_var.save`
    - `model_history_LSTMDC.pkl`, `model_history_LSTMAC.pkl`
- `templates/` and `templates/firstapp/` — templates for pages such as `forecast.html`, `model_graphs.html`, `test_model.html`, `login.html`, `signup.html`.

Important dependencies
----------------------
- See `requirements.txt` (notable packages: `tensorflow==2.19.0`, `keras`, `pandas`, `scikit-learn`, `django==5.2.4`).
- Models require TensorFlow/Keras and the same scikit-learn version used to save scalers.


Python 3.10.0

from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from .forms import SignUpForm
from django.contrib.auth.forms import AuthenticationForm
from tensorflow import keras
import numpy as np
import joblib
import os
from datetime import datetime, timedelta
import pickle
import pandas as pd


def home(request):
    return render(request, 'home.html')

def forecast(request):
    # Load the entire model (architecture, weights, and optimizer state)
    forecast_values = None
    if request.method == 'POST':
        time_str = request.POST.get('time', '')
        irradiation = request.POST.get('irradiation', '')
        ambient_temp = request.POST.get('ambient_temp', '')
        module_temp = request.POST.get('module_temp', '')
        dc_power = request.POST.get('dc_power', '')
        power_type = request.POST.get('power_type', '')
        interval = request.POST.get('interval', None)
        try:
            irradiation = float(irradiation)
            ambient_temp = float(ambient_temp)
            module_temp = float(module_temp)
            dc_power = float(dc_power)
        except:
            print("Wrong data type entered")

        current_directory = os.getcwd()
        print("current_directory is :",current_directory)

        if power_type == "DC":
            model = keras.models.load_model(r"firstapp\Models\lstm_model_DC.h5")
            
            # Load scaler
            scaler = joblib.load(r'firstapp\Models\DC_scaler_var.save')
            new_input = [irradiation,ambient_temp,module_temp,dc_power ]
            interval = int(interval)
            n_steps = 6
            n_forecast = interval//15

            print("********************************n_steps is:**********************************",n_steps)
            forecast = [np.array([dc_power], dtype=np.float32)]
            
            for i in range(n_forecast):
                # Since your model uses n_steps = 6, you need to build an input sequence of shape (6, 4)
                input_sequence = np.array([new_input] * n_steps)
                # Scale using the same scaler used during training
                input_sequence_scaled = scaler.transform(input_sequence)
                # Reshape to (1, n_steps, n_features) for prediction
                input_sequence_scaled = input_sequence_scaled.reshape((1, n_steps, len(new_input)))
                # Get prediction (scaled, since target was not scaled, direct output is fine)
                predicted_dc_power = model.predict(input_sequence_scaled)
                print(f"Predicted DC_POWER: {predicted_dc_power[0]}")
                new_value = predicted_dc_power[0]
                new_input[-1] = np.float64(new_value)
                #print(current_input)
                forecast.append(new_value)
                print(forecast)

            forecast_values = [float(arr[0]) for arr in forecast]
            print(forecast_values)

            # Convert time_str to datetime object
            start_time = datetime.strptime(time_str, '%Y-%m-%dT%H:%M')
            # Generate list of 6 datetime values with 15-min intervals
            time_list = [start_time + timedelta(minutes=15 * i) for i in range(n_forecast+1)]
            time_str_list = [dt.strftime('%Y-%m-%dT%H:%M') for dt in time_list]
            print(time_str_list)
            title_value = 'DC Power Generated in KW'
            context = {'forecast_values': forecast_values, 'time_str_list':time_str_list, 'title_value' : title_value }
            return render(request, 'firstapp/forecast.html',context)
        elif power_type == "AC":
            model = keras.models.load_model(r"firstapp\Models\lstm_model_AC.h5")
            
            # Load scaler
            scaler = joblib.load(r'firstapp\Models\AC_scaler_var.save')
            new_input = [irradiation,ambient_temp,module_temp,dc_power ]
            interval = int(interval)
            n_steps = 6
            n_forecast = interval//15

            print("********************************n_steps is:**********************************",n_steps)
            forecast = [np.array([dc_power], dtype=np.float32)]
            
            for i in range(n_forecast):
                # Since your model uses n_steps = 6, you need to build an input sequence of shape (6, 4)
                input_sequence = np.array([new_input] * n_steps)
                # Scale using the same scaler used during training
                input_sequence_scaled = scaler.transform(input_sequence)
                # Reshape to (1, n_steps, n_features) for prediction
                input_sequence_scaled = input_sequence_scaled.reshape((1, n_steps, len(new_input)))
                # Get prediction (scaled, since target was not scaled, direct output is fine)
                predicted_ac_power = model.predict(input_sequence_scaled)
                print(f"Predicted AC_POWER: {predicted_ac_power[0]}")
                new_value = predicted_ac_power[0]
                new_input[-1] = np.float64(new_value)
                #print(current_input)
                forecast.append(new_value)
                print(forecast)

            forecast_values = [float(arr[0]*10) for arr in forecast]
            print(forecast_values)

            # Convert time_str to datetime object
            start_time = datetime.strptime(time_str, '%Y-%m-%dT%H:%M')
            # Generate list of 6 datetime values with 15-min intervals
            time_list = [start_time + timedelta(minutes=15 * i) for i in range(n_forecast+1)]
            time_str_list = [dt.strftime('%Y-%m-%dT%H:%M') for dt in time_list]
            print(time_str_list)
            title_value = 'AC Power Generated in KW'
            context = {'forecast_values': forecast_values, 'time_str_list':time_str_list, 'title_value' : title_value }
            return render(request, 'firstapp/forecast.html',context)
    else:
        context = {'forecast_values': forecast_values}
        return render(request, 'firstapp/forecast.html',context)


def model_graphs(request):
    # Load from file
    with open(r'firstapp\Models\model_history_LSTMAC.pkl', 'rb') as f:
        loaded_AC_dict = pickle.load(f)
    
    with open(r'firstapp\Models\model_history_LSTMDC.pkl', 'rb') as f:
        loaded_DC_dict = pickle.load(f)

    dict1 = {'Decision Tree' : 83, 'Random Forecast':85, 'SVM':79,'Ensemble Model':91, 'LSTM':99}
    dict2 = {'Decision Tree' : 85, 'Random Forecast':81, 'SVM':81,'Ensemble Model':90, 'LSTM':99}

    model_names = ['Decision Tree', 'Random Forecast', 'SVM', 'Ensemble Model', 'LSTM']
    set1 = [dict1[name] for name in model_names]
    set2 = [dict2[name] for name in model_names]


    #print(loaded_AC_dict)
    context = {
    "loss1": loaded_DC_dict['loss'],
    "val_loss1": loaded_DC_dict['val_loss'],
    "loss2": loaded_AC_dict['loss'],
    "val_loss2": loaded_AC_dict['val_loss'],
    'model_names': model_names,
    'set1': set1,
    'set2': set2}

    return render(request, 'firstapp/model_graphs.html',context)


# Helper function to create sequences
def create_sequences(X, y, n_steps):
    X_seq, y_seq = [], []
    for i in range(len(X) - n_steps):
        X_seq.append(X[i:(i + n_steps)])
        y_seq.append(y[i + n_steps])
    return np.array(X_seq), np.array(y_seq)  


def train_model(request):
    plant = pd.read_csv("firstapp\Dataset\SolarPlantData.csv")
    plant['DC_POWER_LAG1'] = plant['DC_POWER'].shift(1)
    plant['AC_POWER_LAG1'] = plant['AC_POWER'].shift(1)
    # Drop first row with NaN lag
    plant = plant.dropna().reset_index(drop=True)

    features1 = ['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'DC_POWER_LAG1']
    features2 = ['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'AC_POWER_LAG1']
    target1 = 'DC_POWER'
    target2 = 'AC_POWER'

    X1 = plant[features1]
    y1 = plant[target1]

    # Load DC scaler
    scaler = joblib.load(r'firstapp\Models\DC_scaler_var.save')
    # Scale using the same scaler used during training
    X1_scaled = scaler.transform(X1)
    y1 = y1.values.reshape(-1, 1)

    X2 = plant[features2]
    y2 = plant[target2]

    # Load AC scaler
    scaler = joblib.load(r'firstapp\Models\AC_scaler_var.save')
    # Scale using the same scaler used during training
    X2_scaled = scaler.transform(X2)
    y2 = y2.values.reshape(-1, 1)

    n_steps = 6
    X1_seq, y1_seq = create_sequences(X1_scaled, y1, n_steps)
    X2_seq, y2_seq = create_sequences(X2_scaled, y2, n_steps)

    model1 = keras.models.load_model(r"firstapp\Models\lstm_model_DC.h5")
    model2 = keras.models.load_model(r"firstapp\Models\lstm_model_AC.h5")

    max_points = min(len(y1), len(y2))

    if request.method == 'POST':
        try:
            N = int(request.POST.get('num_points', 10))

            N = max(1, min(N, max_points))  # clamp between 1 and max_points
        except ValueError:
            N = 10
    else:
        N = 10

    y1_pred = model1.predict(X1_seq[500:N+500])
    y2_pred = model2.predict(X2_seq[500:N+500])

    context = {
        'num_points': N,
        'max_points': max_points,
        'plot_data': {
            'y1': y1[500:N+500].flatten().tolist(),
            'y1_pred': y1_pred.flatten().tolist(),
            'y2': y2[500:N+500].flatten().tolist(),
            'y2_pred': y2_pred.flatten().tolist()
        }}
    
    print(y1[500:N+500].flatten().tolist())
    
    return render(request, 'firstapp/test_model.html',context)


def signup_view(request):
    if request.method == 'POST':
        form = SignUpForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('login')
    else:
        form = SignUpForm()
    return render(request, 'firstapp/signup.html', {'form': form})

def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('home')  # Change "home" to your home page's URL name
    else:
        form = AuthenticationForm()
    return render(request, 'firstapp/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')

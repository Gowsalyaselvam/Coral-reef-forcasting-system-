from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import pickle
import pandas as pd
import numpy as np
from flask import session
import uuid
import json
from datetime import datetime
from PIL import Image

import cv2
import os
import os

import cv2
import supervision as sv
from ultralytics import YOLO
import matplotlib.image as mpimg
yolomodel = YOLO(f'best.pt')
import tensorflow as tf

import os
import PIL
import cv2
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from keras.layers import LSTM
# Load the saved model
model = Sequential()
model.add(LSTM(100, input_shape=(1, 3)))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')

model.load_weights("model.h5")

# Verify the model summary
model.summary()
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import pyplot
with open("scaler_X.pkl", "rb") as f:
    scaler_X = pickle.load(f)

with open("scaler_y.pkl", "rb") as f:
    scaler_y = pickle.load(f)
def corereefdetection(iamge1):
    try:
        image = cv2.imread(iamge1)
        print(iamge1)
        results = yolomodel(image)[0]
        detections = sv.Detections.from_ultralytics(results)

        bounding_box_annotator = sv.BoundingBoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        annotated_image = bounding_box_annotator.annotate(
            scene=image, detections=detections)
        annotated_image = label_annotator.annotate(
            scene=annotated_image, detections=detections)
        from collections import Counter
        predictedclass=results.boxes.cls.tolist()
        percentages = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}
        count_dict = Counter(predictedclass)
        weighted_sum = sum(count_dict.get(i, 0) * percentages[i] for i in range(4))
        print(weighted_sum)
        return weighted_sum
    except:
        return 0

app = Flask(__name__)
app.config['SESSION_TYPE'] = 'memcached'
app.config['SECRET_KEY'] = 'super secret key'

CORS(app, resources={r"/*": {"origins": "*"}}) 

@app.route('/')
def hello():
    message= ''
    return render_template("home.html",message = message,name="CorelReef")

@app.route('/index')
def index():
    message= ''
    return render_template("home.html",message = message,name="CorelReef")


@app.route('/detect', methods=['POST'])
def detect():
    photo=request.files["photo"]
    photo_name = photo.filename
    ndays = int(request.form.get('ndays'))
   
    photo.save("static/corelreef/" + photo_name)
    weighted_sum=corereefdetection("static/corelreef/" + photo_name)
    future_dates = pd.date_range(start=datetime.today().date() , periods=ndays, freq='D')

    future_df = pd.DataFrame({
        "Date": future_dates,
        "temperature": np.random.uniform(15, 22, len(future_dates)),   
        "dissolved_oxygen": np.random.uniform(5, 7, len(future_dates)),
        "pH": np.random.uniform(5, 7, len(future_dates)),
    })

    X_future = future_df[['temperature', 'dissolved_oxygen', 'pH']]
    X_scaled = scaler_X.fit_transform(X_future)
    X_scaled = np.reshape(X_scaled, (X_scaled.shape[0], 1, X_scaled.shape[1]))
    y_pred_scaled = model.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    if(weighted_sum>0.5):
        future_df["waterpollutionlevel"] = y_pred+2
    else:
        future_df["waterpollutionlevel"] = y_pred
    print(y_pred)

    
  
    plt.figure(figsize=(12, 6))
    plt.plot(future_df["Date"], future_df["waterpollutionlevel"], marker="o", linestyle="-", label="Predicted Water pollution")
    plt.xlabel("Date")
    plt.ylabel("Water Pollution")
    plt.title(f'Predicted Water pollution for Next {ndays} days')
    plt.xticks(rotation=45) 
    plt.legend()
    plt.grid()
    plt.savefig("static/predicted_water_pollution.png", dpi=300, bbox_inches="tight")
    table_html = future_df.to_html(classes="table table-bordered", index=False)
  

    return render_template("result.html",table=table_html)
  
 


@app.route('/home')
def home():
    message= ''
    return render_template("home.html",message = message,name="CorelReef")



if __name__ == '__main__':
    app.run(debug=True)

import matplotlib
# CRITICAL: This must be at the top to prevent the 'Main thread not in main loop' error
matplotlib.use('Agg') 

from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.conf import settings
from django.core.files.storage import FileSystemStorage

import os
import io
import base64
import pickle
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Keras/TensorFlow imports
from keras.models import Sequential, load_model, Model
from keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input, Activation
from keras.optimizers import Adam
from keras.layers import MaxPooling2D, Convolution2D

# XAI Library imports
from lime import lime_image
from skimage.segmentation import mark_boundaries

# Initialize Global Explainer
explainer = lime_image.LimeImageExplainer()

# get Grad Cam Image
def getGradCam(img, model):
    # Note: Ensure the layer index [-7] matches your specific nasnet_weights model architecture
    feature_model = Model(model.inputs, model.layers[-7].output)
    predict = feature_model.predict(img)
    predict = predict[0]
    # Selecting channel 24 for visualization - common for specific feature detection
    pred = predict[:,:,24] if predict.shape[-1] > 24 else predict[:,:,0]
    pred = pred * 255
    pred = cv2.resize(pred, (150, 150))
    # Convert to heatmap
    heatmap = cv2.applyColorMap(np.uint8(pred), cv2.COLORMAP_JET)
    return heatmap

# Function to classify image as fake or real
def classifyImage(image_path, nasnet_model):
    # 1. Preprocessing for prediction
    image = cv2.imread(image_path)
    img_resized = cv2.resize(image, (32, 32))
    im2arr = np.array(img_resized)
    im2arr = im2arr.reshape(1, 32, 32, 3)
    img_normalized = im2arr.astype('float32') / 255.0
    
    # 2. Prediction
    predict_probs = nasnet_model.predict(img_normalized)
    prediction_class = np.argmax(predict_probs)
    status = "Real" if prediction_class != 0 else "Fake"

    # 3. Grad-CAM
    grad_cam = getGradCam(img_normalized, nasnet_model)

    # 4. Generate Lime explanation
    # we pass the prediction function of the model
    explanation = explainer.explain_instance(img_normalized[0].astype('double'), 
                                             nasnet_model.predict, 
                                             top_labels=5, 
                                             hide_color=0, 
                                             num_samples=100)
    
    # Visualize the explanation
    temp, mask = explanation.get_image_and_mask(explanation.top_labels[0], 
                                                positive_only=True, 
                                                num_features=5, 
                                                hide_rest=False)
    
    lime_marking = mark_boundaries(temp, mask)
    lime_marking = cv2.resize(lime_marking, (150, 150), interpolation=cv2.INTER_LANCZOS4)

    # 5. Prepare Input Image for display
    display_img = cv2.resize(image, (150, 150))
    display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
    cv2.putText(display_img, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # 6. Plotting with Matplotlib
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(display_img)
    plt.title("Input (" + status + ")")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(grad_cam)
    plt.title('Grad-CAM Heatmap')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(lime_marking)
    plt.title('LIME Explanation')
    plt.axis('off')

    # Save plot to base64 string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close() # Important to free memory
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    return img_b64

def SingleImage(request):
    return render(request, 'SingleImage.html', {})

def SingleImageAction(request):
    if request.method == 'POST':
        if 't1' not in request.FILES:
            return HttpResponse("No file uploaded")
            
        filename = request.FILES['t1'].name
        img_file = request.FILES['t1'].read()
        
        # Ensure static directory exists
        path = "DetectionApp/static/"
        if not os.path.exists(path):
            os.makedirs(path)
            
        full_path = os.path.join(path, filename)
        with open(full_path, "wb") as file:
            file.write(img_file)

        # Load model (Consider loading this once globally for better performance)
        model_path = "model/nasnet_weights.hdf5"
        if not os.path.exists(model_path):
             return HttpResponse("Model weights not found at " + model_path)
             
        model = load_model(model_path)
        
        img_b64 = classifyImage(full_path, model)
        
        context = {'data': "Detection Output", 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def UserLoginAction(request):
    if request.method == 'POST':
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if username == 'admin' and password == 'admin':
            context = {'data': 'Welcome ' + username}
            return render(request, "UserScreen.html", context)
        else:
            context = {'data': 'Invalid username'}
            return render(request, 'UserLogin.html', context)

def UserLogin(request):
    return render(request, 'UserLogin.html', {})

def index(request):
    return render(request, 'index.html', {})
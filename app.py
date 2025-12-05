from flask import Flask, redirect, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os


app = Flask(__name__)

model_mobilenet = load_model('MobileNetv2_leaf.h5', compile=False)
model_resnet = load_model('Resnet_leaf.h5', compile=False)
model_inceptionv3 = load_model('Inceptionv3_leaf.h5', compile=False)
model_efficientnet = load_model('efficientnet_leaf.h5', compile=False)
model_lenet = load_model('lenet_leaf.h5', compile=False)

def predict_image(image_path, model):
    img = image.load_img(image_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(np.array(prediction))
    return prediction, predicted_class_index

def predict_image75(image_path, model):
    img = image.load_img(image_path, target_size=(75, 75))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(np.array(prediction))
    return prediction, predicted_class_index

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def index():
    models = {
        'MobileNetV2': model_mobilenet,
        'ResNet50': model_resnet,
        'InceptionV3': model_inceptionv3,
        'EfficientNetB3': model_efficientnet,
        'LeNet-5': model_lenet
    }
    class_names = ['Healthy', 'Bacterial leaf blight', 'Brown spot', 'Leaf smut']
    treatments = {
        'Healthy': 'The leaf is healthy - NO TREATMENT',
        'Bacterial leaf blight': 'Treating bacterial leaf blight disease in paddy crops typically involves a multi-faceted approach. Culturally, practices like crop rotation, proper irrigation, and field sanitation are crucial to reduce disease pressure. Chemical control methods include the targeted use of copper-based fungicides or antibiotics, while biological measures such as biopesticides and induced systemic resistance can complement these efforts. Integrated pest management strategies, incorporating monitoring and adjustment of control measures, are essential for effective management. Additionally, planting resistant or tolerant varieties offers a sustainable solution. Consulting with agricultural experts for region-specific advice ensures the adoption of appropriate and safe practices for disease management.',
        'Brown spot': 'Managing brown spot disease in paddy crops typically involves a combination of cultural, chemical, and biological methods. Culturally, practices such as crop rotation, proper water management to avoid waterlogging, and removal of crop debris can help reduce disease pressure. Chemical control measures include the application of fungicides containing active ingredients like azoxystrobin or tricyclazole, applied according to recommended dosage and timing. Biological control methods, such as the use of biofungicides containing beneficial microorganisms like Trichoderma spp., can also contribute to disease suppression. Integrated pest management strategies, including regular monitoring and early detection of symptoms, are essential for effective control. Additionally, planting resistant or tolerant varieties and practicing appropriate field hygiene are crucial for long-term management of brown spot in paddy crops. Consulting with agricultural experts for tailored recommendations based on local conditions is advisable for optimal disease management.',
        'Leaf smut': 'Managing leaf smut disease in paddy crops requires a comprehensive approach that integrates cultural, chemical, and biological methods. Culturally, practices such as crop rotation with non-host crops, proper field drainage, and removal of infected plant debris can help reduce disease incidence. Chemical control involves the application of systemic fungicides such as carboxin or thiram during seed treatment or early stages of crop growth to protect seedlings from infection. Biological control methods, including the use of biofungicides containing antagonistic microorganisms like Trichoderma spp., can also aid in disease suppression. Implementing integrated pest management strategies, such as regular scouting for symptoms and implementing control measures at the appropriate timing, is crucial for effective management. Additionally, planting resistant or tolerant varieties, where available, and promoting overall crop health through balanced fertilization and irrigation practices can contribute to minimizing leaf smut impact. Consulting with local agricultural experts for tailored recommendations based on specific environmental conditions and disease severity is essential for successful management of leaf smut in paddy crops.'
    }
    predictions = {}

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            file_path = os.path.join('static', 'images', file.filename)
            file.save(file_path)

            for model_name, model in models.items():
                if model_name != 'InceptionV3':
                    prediction, predicted_class_index = predict_image(file_path, model)
                    predicted_class = class_names[predicted_class_index]
                    predictions[model_name] = {'class': predicted_class, 'confidence': prediction[0][predicted_class_index]}
                else:
                    prediction, predicted_class_index = predict_image75(file_path, model)
                    predicted_class = class_names[predicted_class_index]
                    predictions[model_name] = {'class': predicted_class, 'confidence': prediction[0][predicted_class_index]}

            predicted_treatment = treatments.get(predicted_class, '')
            return render_template('index.html', predictions=predictions, image_path=file_path, predicted_treatment=predicted_treatment, show_treatment_button=True)
    return render_template('index.html', predictions=None, image_path=None, predicted_treatment=None, show_treatment_button=False)

if __name__ == '__main__':
    app.run()
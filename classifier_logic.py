import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

MODEL_PATH = "modelo_cartas.h5"

model = load_model(MODEL_PATH)
class_names = ["magic", "pokemon"]
IMG_SIZE = 224

def preprocesar_imagen(imagen_pil):
    img = imagen_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    # preprocess_input de EfficientNet (escala correctamente)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def clasificar_imagen(imagen_pil):
    img_array = preprocesar_imagen(imagen_pil)
    predicciones = model.predict(img_array, verbose=0)[0]
    indice = np.argmax(predicciones)
    confianza = float(predicciones[indice])
    clase = class_names[indice]
    return clase, confianza, predicciones

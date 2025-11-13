import os
import pickle
from services.vectorizeService import vetorizador,encode_Y
from services.trainingService import model_training

def save_vetorizador():
    created_vetorizador = vetorizador()
    pathFile = 'models/vetorizador_FirstAI.pkl'
    
    os.makedirs(os.path.dirname(pathFile), exist_ok=True)
    
    with open(pathFile, "wb") as f:
        pickle.dump(created_vetorizador, f)
        print("Vetorizador salvo com sucesso")


def save_encoderY():
    created_encoder = encode_Y()
    pathFile = 'models/encoderY_FirstAI.pkl'
    
    os.makedirs(os.path.dirname(pathFile), exist_ok=True)
    
    with open(pathFile, "wb") as f:
        pickle.dump(created_encoder, f)
        print("encoderY salvo com sucesso")
        

def save_model():
    FirstAI = model_training()
    
    pathFile = "models/model_FirstAI.json"
    
    os.makedirs(os.path.dirname(pathFile), exist_ok=True)
    FirstAI.save_model(pathFile)
    print("Model save with Success")

    
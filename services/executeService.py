import os
import joblib
import xgboost as xgb
from services.datasetService import create_dataframe

class DiagnosticAI:
    def __init__(self, caminhoModelo: str):
        self.caminho_raiz = caminhoModelo
        self.FirstAI = xgb.XGBClassifier()
        self.FirstAI.load_model(os.path.join(self.caminho_raiz, 'model_FirstAI.json'))
        self.vetorizadortfidf = joblib.load(os.path.join(self.caminho_raiz,'vetorizador_FirstAI.pkl'))
        self.encoderYpronto = joblib.load(os.path.join(self.caminho_raiz,'encoderY_FirstAI.pkl'))
        
    def predict_symple(self, symptoms:str):
        if isinstance(symptoms,list):
            symptoms_string = " ".join(symptoms)
        else:
            symptoms_string = symptoms
            
        vector_symptoms = self.vetorizadortfidf.transform([symptoms_string])
        predict = self.FirstAI.predict(vector_symptoms)
        diagnostic = self.encoderYpronto.classes_[int(predict[0])] if hasattr(self.encoderYpronto,'classes_') else str(predict[0])
        labelY = create_dataframe()["diagnostico"].astype(str).unique()
        label_pred = [labelY[int(diagnostic[0])]]
        
        return  label_pred
        
        
    
    
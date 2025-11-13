from fastapi import APIRouter
from services.executeService import DiagnosticAI

diagnosticoAI = DiagnosticAI(caminhoModelo='models')

router = APIRouter(tags=["Discover symptoms"])

@router.get("/")
async def root():
    return {"Message":"Hello user"}

@router.get("/predict/")
async def predict(symptoms:str):
    symptoms_list = symptoms.split(',')
    
    previst_diagnostic = diagnosticoAI.predict_symple(symptoms_list)
    
    return{
        "diagnostic": previst_diagnostic
    }
    
        
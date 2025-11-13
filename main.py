import uvicorn
from api.symptomsAPI import router as symptomsRouter
from fastapi import FastAPI

app = FastAPI(title="FirstAI API")
app.include_router(symptomsRouter)

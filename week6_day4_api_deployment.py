import numpy as np
from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from pydantic import BaseModel,Field
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
feature_names=['soil_moisture','temperature_c','humidity_pct','days_since_irrigation']
app=FastAPI(title='AgriSense Crop Treatment API',version='1.0.0',docs_url=None)
@app.get('/docs',include_in_schema=False)
def docs():return get_swagger_ui_html(openapi_url='./openapi.json',title='AgriSense API Docs')
class FieldReading(BaseModel):
    soil_moisture:float=Field(ge=0,le=1)
    temperature_c:float
    humidity_pct:float=Field(ge=0,le=100)
    days_since_irrigation:float=Field(ge=0)
class BatchReadings(BaseModel):readings:list[FieldReading]
def train_treatment_model():
    rng=np.random.RandomState(42);n=1000
    soil=rng.uniform(0,1,n);temp=rng.uniform(15,45,n);humidity=rng.uniform(10,100,n);days=rng.uniform(0,25,n)
    X=np.column_stack([soil,temp,humidity,days]);risk=3*(1-soil)+.08*(temp-25)+.04*(50-humidity)+.15*days;y=(risk>3.5).astype(int)
    return Pipeline([('scaler',StandardScaler()),('classifier',LogisticRegression(max_iter=1000,random_state=42))]).fit(X,y)
model=train_treatment_model()
def make_prediction(reading):
    X=np.array([[reading.soil_moisture,reading.temperature_c,reading.humidity_pct,reading.days_since_irrigation]]);p=float(model.predict_proba(X)[0,1]);return {'treatment_probability':p,'needs_treatment':bool(p>0.5),'risk_level':'high' if p>=.75 else 'medium' if p>.5 else 'low'}
@app.get('/')
def root():return {'message':'AgriSense crop-treatment prediction API'}
@app.get('/health')
def health():return {'status':'healthy','model_loaded':model is not None}
@app.get('/model_info')
def model_info():return {'version':app.version,'model_type':'LogisticRegression','features':feature_names}
@app.post('/predict')
def predict(reading:FieldReading):return make_prediction(reading)
@app.post('/batch_predict')
def batch_predict(batch:BatchReadings):
    predictions=[make_prediction(r) for r in batch.readings];return {'predictions':predictions,'count':len(predictions)}

"""
PredictX: Machine Learning-based Predictive Maintenance System
Analyzes industrial data to identify potential equipment failures.
"""

import os
import json
import pickle
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import joblib
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="PredictX",
    description="Machine Learning-based Predictive Maintenance System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///predictx.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

PREDICTIONS_COUNTER = Counter('predictx_predictions_total', 'Total predictions made', ['result'])
PREDICTION_LATENCY = Histogram('predictx_prediction_latency_seconds', 'Prediction latency')
MODEL_ACCURACY = Gauge('predictx_model_accuracy', 'Current model accuracy')
ACTIVE_ALERTS = Gauge('predictx_active_alerts', 'Number of active maintenance alerts')


class EquipmentStatus(str, Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    MAINTENANCE = "maintenance"


class Equipment(Base):
    __tablename__ = "equipment"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, index=True)
    type = Column(String(50))
    location = Column(String(100))
    installation_date = Column(DateTime)
    status = Column(String(20), default=EquipmentStatus.HEALTHY.value)
    metadata = Column(Text)


class SensorReading(Base):
    __tablename__ = "sensor_readings"
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(Integer, index=True)
    timestamp = Column(DateTime, index=True)
    temperature = Column(Float)
    vibration = Column(Float)
    pressure = Column(Float)
    humidity = Column(Float)
    voltage = Column(Float)
    current = Column(Float)
    rpm = Column(Float)


class MaintenanceRecord(Base):
    __tablename__ = "maintenance_records"
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(Integer, index=True)
    timestamp = Column(DateTime, index=True)
    type = Column(String(50))
    description = Column(Text)
    cost = Column(Float)
    downtime_hours = Column(Float)
    performed_by = Column(String(100))


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, index=True)
    equipment_id = Column(Integer, index=True)
    timestamp = Column(DateTime, index=True)
    failure_probability = Column(Float)
    predicted_failure_type = Column(String(50))
    confidence = Column(Float)
    model_version = Column(String(20))
    actual_outcome = Column(String(20), nullable=True)


Base.metadata.create_all(bind=engine)


@dataclass
class ModelArtifact:
    model: Any
    scaler: StandardScaler
    label_encoder: LabelEncoder
    feature_names: List[str]
    version: str
    trained_at: datetime
    metrics: Dict[str, float]


class SensorData(BaseModel):
    equipment_id: int
    timestamp: datetime
    temperature: float
    vibration: float
    pressure: float
    humidity: float
    voltage: float
    current: float
    rpm: float


class PredictionRequest(BaseModel):
    equipment_id: int
    sensor_data: SensorData


class BatchPredictionRequest(BaseModel):
    equipment_id: int
    readings: List[SensorData]


class ModelTrainingRequest(BaseModel):
    equipment_type: Optional[str] = None
    days_back: int = 90
    test_size: float = 0.2
    model_type: str = "xgboost"


class EquipmentCreate(BaseModel):
    name: str
    type: str
    location: str
    installation_date: datetime
    metadata: Dict[str, Any] = {}


class MaintenanceCreate(BaseModel):
    equipment_id: int
    type: str
    description: str
    cost: float
    downtime_hours: float
    performed_by: str


model_artifact: Optional[ModelArtifact] = None
MODEL_PATH = "models/predictx_model.pkl"


def generate_synthetic_data(n_samples: int = 10000) -> pd.DataFrame:
    np.random.seed(42)
    data = {
        'temperature': np.random.normal(70, 15, n_samples),
        'vibration': np.random.exponential(2, n_samples),
        'pressure': np.random.normal(100, 20, n_samples),
        'humidity': np.random.uniform(30, 80, n_samples),
        'voltage': np.random.normal(480, 20, n_samples),
        'current': np.random.normal(10, 3, n_samples),
        'rpm': np.random.normal(1800, 200, n_samples),
    }
    df = pd.DataFrame(data)

    failure_score = (
        (df['temperature'] > 85).astype(int) * 0.3 +
        (df['vibration'] > 5).astype(int) * 0.4 +
        (df['pressure'] > 130).astype(int) * 0.2 +
        (df['voltage'] < 450).astype(int) * 0.1
    )
    df['failure'] = (failure_score + np.random.normal(0, 0.1, n_samples) > 0.5).astype(int)

    failure_types = ['overheating', 'bearing_failure', 'pressure_leak', 'electrical_fault']
    df['failure_type'] = np.random.choice(failure_types, n_samples, p=[0.3, 0.3, 0.2, 0.2])
    df.loc[df['failure'] == 0, 'failure_type'] = 'none'

    return df


def train_model(df: pd.DataFrame, model_type: str = "xgboost") -> ModelArtifact:
    feature_cols = ['temperature', 'vibration', 'pressure', 'humidity', 'voltage', 'current', 'rpm']
    X = df[feature_cols]
    y = df['failure']
    y_type = df['failure_type']

    le = LabelEncoder()
    y_type_encoded = le.fit_transform(y_type)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    _, _, y_type_train, y_type_test = train_test_split(
        X_scaled, y_type_encoded, test_size=0.2, random_state=42, stratify=y_type_encoded
    )

    if model_type == "xgboost":
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
    elif model_type == "lightgbm":
        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float((y_pred == y_test).mean()),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }

    artifact = ModelArtifact(
        model=model,
        scaler=scaler,
        label_encoder=le,
        feature_names=feature_cols,
        version=f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        trained_at=datetime.now(),
        metrics=metrics
    )

    return artifact


def load_or_train_model() -> ModelArtifact:
    global model_artifact

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model_artifact = pickle.load(f)
        print(f"Loaded model: {model_artifact.version}")
    else:
        os.makedirs("models", exist_ok=True)
        df = generate_synthetic_data(50000)
        model_artifact = train_model(df, "xgboost")
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model_artifact, f)
        print(f"Trained new model: {model_artifact.version}")

    MODEL_ACCURACY.set(model_artifact.metrics.get("accuracy", 0))
    return model_artifact


def predict_failure(sensor_data: SensorData) -> Dict[str, Any]:
    global model_artifact
    if model_artifact is None:
        load_or_train_model()

    features = np.array([[
        sensor_data.temperature,
        sensor_data.vibration,
        sensor_data.pressure,
        sensor_data.humidity,
        sensor_data.voltage,
        sensor_data.current,
        sensor_data.rpm
    ]])

    features_scaled = model_artifact.scaler.transform(features)
    failure_prob = model_artifact.model.predict_proba(features_scaled)[0, 1]
    failure_pred = model_artifact.model.predict(features_scaled)[0]

    if failure_pred == 1:
        type_probs = model_artifact.model.predict_proba(features_scaled)[0]
        type_idx = np.argmax(type_probs)
        predicted_type = model_artifact.label_encoder.inverse_transform([type_idx])[0]
        confidence = float(type_probs[type_idx])
    else:
        predicted_type = "none"
        confidence = 1.0 - failure_prob

    status = EquipmentStatus.HEALTHY
    if failure_prob > 0.7:
        status = EquipmentStatus.CRITICAL
    elif failure_prob > 0.4:
        status = EquipmentStatus.WARNING

    return {
        "failure_probability": float(failure_prob),
        "predicted_failure_type": predicted_type,
        "confidence": float(confidence),
        "status": status.value,
        "model_version": model_artifact.version,
        "timestamp": datetime.now().isoformat()
    }


@app.on_event("startup")
async def startup():
    load_or_train_model()
    db = SessionLocal()
    try:
        if db.query(Equipment).count() == 0:
            sample_equipment = [
                Equipment(name="Pump-001", type="centrifugal_pump", location="Building A - Floor 1",
                         installation_date=datetime(2022, 1, 15)),
                Equipment(name="Compressor-002", type="air_compressor", location="Building A - Floor 2",
                         installation_date=datetime(2021, 6, 20)),
                Equipment(name="Motor-003", type="induction_motor", location="Building B - Floor 1",
                         installation_date=datetime(2023, 3, 10)),
                Equipment(name="Turbine-004", type="steam_turbine", location="Building C - Basement",
                         installation_date=datetime(2020, 11, 5)),
                Equipment(name="Generator-005", type="diesel_generator", location="Building D - Roof",
                         installation_date=datetime(2022, 8, 30)),
            ]
            db.add_all(sample_equipment)
            db.commit()
    finally:
        db.close()


@app.get("/")
async def root():
    return {
        "name": "PredictX",
        "version": "1.0.0",
        "description": "ML-based Predictive Maintenance System",
        "model_version": model_artifact.version if model_artifact else "not_loaded",
        "model_accuracy": model_artifact.metrics.get("accuracy", 0) if model_artifact else 0
    }


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/api/equipment")
async def list_equipment():
    db = SessionLocal()
    try:
        equipment = db.query(Equipment).all()
        return {
            "equipment": [
                {
                    "id": e.id,
                    "name": e.name,
                    "type": e.type,
                    "location": e.location,
                    "installation_date": e.installation_date.isoformat() if e.installation_date else None,
                    "status": e.status
                }
                for e in equipment
            ]
        }
    finally:
        db.close()


@app.post("/api/equipment")
async def create_equipment(equipment: EquipmentCreate):
    db = SessionLocal()
    try:
        eq = Equipment(
            name=equipment.name,
            type=equipment.type,
            location=equipment.location,
            installation_date=equipment.installation_date,
            metadata=json.dumps(equipment.metadata)
        )
        db.add(eq)
        db.commit()
        db.refresh(eq)
        return {"id": eq.id, "message": "Equipment created"}
    finally:
        db.close()


@app.get("/api/equipment/{equipment_id}")
async def get_equipment(equipment_id: int):
    db = SessionLocal()
    try:
        eq = db.query(Equipment).filter(Equipment.id == equipment_id).first()
        if not eq:
            raise HTTPException(404, "Equipment not found")

        recent_readings = db.query(SensorReading).filter(
            SensorReading.equipment_id == equipment_id
        ).order_by(SensorReading.timestamp.desc()).limit(100).all()

        recent_predictions = db.query(PredictionLog).filter(
            PredictionLog.equipment_id == equipment_id
        ).order_by(PredictionLog.timestamp.desc()).limit(50).all()

        return {
            "id": eq.id,
            "name": eq.name,
            "type": eq.type,
            "location": eq.location,
            "installation_date": eq.installation_date.isoformat() if eq.installation_date else None,
            "status": eq.status,
            "recent_readings": [
                {
                    "timestamp": r.timestamp.isoformat(),
                    "temperature": r.temperature,
                    "vibration": r.vibration,
                    "pressure": r.pressure,
                    "humidity": r.humidity,
                    "voltage": r.voltage,
                    "current": r.current,
                    "rpm": r.rpm
                }
                for r in recent_readings
            ],
            "recent_predictions": [
                {
                    "timestamp": p.timestamp.isoformat(),
                    "failure_probability": p.failure_probability,
                    "predicted_failure_type": p.predicted_failure_type,
                    "confidence": p.confidence,
                    "model_version": p.model_version
                }
                for p in recent_predictions
            ]
        }
    finally:
        db.close()


@app.post("/api/sensor-data")
async def ingest_sensor_data(data: SensorData, background_tasks: BackgroundTasks):
    db = SessionLocal()
    try:
        reading = SensorReading(
            equipment_id=data.equipment_id,
            timestamp=data.timestamp,
            temperature=data.temperature,
            vibration=data.vibration,
            pressure=data.pressure,
            humidity=data.humidity,
            voltage=data.voltage,
            current=data.current,
            rpm=data.rpm
        )
        db.add(reading)
        db.commit()

        background_tasks.add_task(process_reading, data.equipment_id, data)
        return {"message": "Sensor data ingested"}
    finally:
        db.close()


async def process_reading(equipment_id: int, data: SensorData):
    with PREDICTION_LATENCY.time():
        result = predict_failure(data)

    db = SessionLocal()
    try:
        eq = db.query(Equipment).filter(Equipment.id == equipment_id).first()
        if eq:
            eq.status = result["status"]
            db.commit()

        pred_log = PredictionLog(
            equipment_id=equipment_id,
            timestamp=datetime.now(),
            failure_probability=result["failure_probability"],
            predicted_failure_type=result["predicted_failure_type"],
            confidence=result["confidence"],
            model_version=result["model_version"]
        )
        db.add(pred_log)
        db.commit()

        if result["status"] in ["warning", "critical"]:
            ACTIVE_ALERTS.inc()
            PREDICTIONS_COUNTER.labels(result="alert").inc()
        else:
            PREDICTIONS_COUNTER.labels(result="normal").inc()
    finally:
        db.close()


@app.post("/api/predict")
async def predict(request: PredictionRequest):
    with PREDICTION_LATENCY.time():
        result = predict_failure(request.sensor_data)

    db = SessionLocal()
    try:
        pred_log = PredictionLog(
            equipment_id=request.equipment_id,
            timestamp=datetime.now(),
            failure_probability=result["failure_probability"],
            predicted_failure_type=result["predicted_failure_type"],
            confidence=result["confidence"],
            model_version=result["model_version"]
        )
        db.add(pred_log)
        db.commit()

        if result["status"] in ["warning", "critical"]:
            PREDICTIONS_COUNTER.labels(result="alert").inc()
        else:
            PREDICTIONS_COUNTER.labels(result="normal").inc()
    finally:
        db.close()

    return result


@app.post("/api/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    results = []
    for reading in request.readings:
        with PREDICTION_LATENCY.time():
            result = predict_failure(reading)
        result["timestamp"] = reading.timestamp.isoformat()
        results.append(result)

    return {"predictions": results, "count": len(results)}


@app.get("/api/predictions/{equipment_id}")
async def get_predictions(equipment_id: int, limit: int = 100):
    db = SessionLocal()
    try:
        preds = db.query(PredictionLog).filter(
            PredictionLog.equipment_id == equipment_id
        ).order_by(PredictionLog.timestamp.desc()).limit(limit).all()

        return {
            "predictions": [
                {
                    "timestamp": p.timestamp.isoformat(),
                    "failure_probability": p.failure_probability,
                    "predicted_failure_type": p.predicted_failure_type,
                    "confidence": p.confidence,
                    "model_version": p.model_version,
                    "actual_outcome": p.actual_outcome
                }
                for p in preds
            ]
        }
    finally:
        db.close()


@app.post("/api/model/train")
async def train_model_endpoint(request: ModelTrainingRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(retrain_model, request)
    return {"message": "Model training started in background"}


async def retrain_model(request: ModelTrainingRequest):
    global model_artifact
    db = SessionLocal()
    try:
        query = db.query(SensorReading).join(Equipment)
        if request.equipment_type:
            query = query.filter(Equipment.type == request.equipment_type)

        cutoff = datetime.now() - timedelta(days=request.days_back)
        query = query.filter(SensorReading.timestamp >= cutoff)

        readings = query.all()
        if len(readings) < 100:
            print("Insufficient data for training")
            return

        df = pd.DataFrame([{
            'temperature': r.temperature,
            'vibration': r.vibration,
            'pressure': r.pressure,
            'humidity': r.humidity,
            'voltage': r.voltage,
            'current': r.current,
            'rpm': r.rpm,
            'failure': 0,
            'failure_type': 'none'
        } for r in readings])

        model_artifact = train_model(df, request.model_type)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model_artifact, f)

        MODEL_ACCURACY.set(model_artifact.metrics.get("accuracy", 0))
        print(f"Model retrained: {model_artifact.version}")
    finally:
        db.close()


@app.post("/api/maintenance")
async def log_maintenance(record: MaintenanceCreate):
    db = SessionLocal()
    try:
        maint = MaintenanceRecord(
            equipment_id=record.equipment_id,
            timestamp=datetime.now(),
            type=record.type,
            description=record.description,
            cost=record.cost,
            downtime_hours=record.downtime_hours,
            performed_by=record.performed_by
        )
        db.add(maint)

        eq = db.query(Equipment).filter(Equipment.id == record.equipment_id).first()
        if eq:
            eq.status = EquipmentStatus.HEALTHY.value

        db.commit()
        ACTIVE_ALERTS.dec()
        return {"message": "Maintenance logged", "id": maint.id}
    finally:
        db.close()


@app.get("/api/maintenance/{equipment_id}")
async def get_maintenance_history(equipment_id: int):
    db = SessionLocal()
    try:
        records = db.query(MaintenanceRecord).filter(
            MaintenanceRecord.equipment_id == equipment_id
        ).order_by(MaintenanceRecord.timestamp.desc()).all()

        return {
            "maintenance_records": [
                {
                    "id": r.id,
                    "timestamp": r.timestamp.isoformat(),
                    "type": r.type,
                    "description": r.description,
                    "cost": r.cost,
                    "downtime_hours": r.downtime_hours,
                    "performed_by": r.performed_by
                }
                for r in records
            ]
        }
    finally:
        db.close()


@app.get("/api/dashboard/summary")
async def dashboard_summary():
    db = SessionLocal()
    try:
        total_equipment = db.query(Equipment).count()
        critical = db.query(Equipment).filter(Equipment.status == EquipmentStatus.CRITICAL.value).count()
        warning = db.query(Equipment).filter(Equipment.status == EquipmentStatus.WARNING.value).count()
        healthy = db.query(Equipment).filter(Equipment.status == EquipmentStatus.HEALTHY.value).count()

        recent_preds = db.query(PredictionLog).order_by(
            PredictionLog.timestamp.desc()
        ).limit(100).all()

        avg_failure_prob = np.mean([p.failure_probability for p in recent_preds]) if recent_preds else 0

        return {
            "total_equipment": total_equipment,
            "status_breakdown": {
                "healthy": healthy,
                "warning": warning,
                "critical": critical
            },
            "average_failure_probability": float(avg_failure_prob),
            "model_version": model_artifact.version if model_artifact else None,
            "model_accuracy": model_artifact.metrics.get("accuracy", 0) if model_artifact else 0
        }
    finally:
        db.close()


@app.post("/api/data/upload")
async def upload_data(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    required_cols = ['equipment_id', 'timestamp', 'temperature', 'vibration',
                     'pressure', 'humidity', 'voltage', 'current', 'rpm']

    if not all(c in df.columns for c in required_cols):
        raise HTTPException(400, f"Missing required columns: {required_cols}")

    db = SessionLocal()
    try:
        for _, row in df.iterrows():
            reading = SensorReading(
                equipment_id=int(row['equipment_id']),
                timestamp=pd.to_datetime(row['timestamp']),
                temperature=float(row['temperature']),
                vibration=float(row['vibration']),
                pressure=float(row['pressure']),
                humidity=float(row['humidity']),
                voltage=float(row['voltage']),
                current=float(row['current']),
                rpm=float(row['rpm'])
            )
            db.add(reading)
        db.commit()
        return {"message": f"Uploaded {len(df)} readings"}
    finally:
        db.close()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)

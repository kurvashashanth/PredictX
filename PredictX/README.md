# PredictX 🔧

A machine learning-based predictive maintenance system that analyzes industrial data to identify potential equipment failures.

## Features

- **Multi-Model Support**: XGBoost, LightGBM, Random Forest
- **Real-time Predictions**: Stream sensor data for instant failure probability
- **Equipment Management**: Track equipment health, location, and maintenance history
- **Automated Retraining**: Scheduled model retraining with new data
- **Prometheus Metrics**: Built-in monitoring and alerting
- **REST API**: Full FastAPI-based API with OpenAPI docs
- **Dashboard API**: Summary endpoints for visualization

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Sensors   │────▶│  Ingestion  │────▶│  Feature    │
│  (IoT/CSV)  │     │   Pipeline  │     │  Engineering│
└─────────────┘     └─────────────┘     └─────────────┘
                                           │
                                           ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Alerting   │◀────│  Prediction │◀────│   Models    │
│  & Dashboard│     │   Engine    │     │ (XGB/LGBM/  │
└─────────────┘     └─────────────┘     │  RF Ensemble)│
                                         └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/PredictX.git
cd PredictX

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your database URL
```

## Configuration

Create `.env` file:

```env
DATABASE_URL=sqlite:///predictx.db
# Or for PostgreSQL:
# DATABASE_URL=postgresql://user:pass@localhost/predictx
```

## Usage

### Start the API Server

```bash
python main.py
```

Server runs at `http://localhost:8001`

API Documentation: `http://localhost:8001/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/metrics` | Prometheus metrics |
| GET | `/api/equipment` | List all equipment |
| POST | `/api/equipment` | Register new equipment |
| GET | `/api/equipment/{id}` | Get equipment details |
| POST | `/api/sensor-data` | Ingest sensor reading |
| POST | `/api/predict` | Single prediction |
| POST | `/api/predict/batch` | Batch predictions |
| GET | `/api/predictions/{id}` | Prediction history |
| POST | `/api/model/train` | Trigger model retraining |
| POST | `/api/maintenance` | Log maintenance |
| GET | `/api/maintenance/{id}` | Maintenance history |
| GET | `/api/dashboard/summary` | Dashboard summary |
| POST | `/api/data/upload` | Upload CSV data |

### Example: Ingest Sensor Data

```bash
curl -X POST http://localhost:8001/api/sensor-data \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_id": 1,
    "timestamp": "2024-01-15T10:30:00",
    "temperature": 85.5,
    "vibration": 6.2,
    "pressure": 135.0,
    "humidity": 65.0,
    "voltage": 440.0,
    "current": 12.5,
    "rpm": 1750
  }'
```

### Example: Get Prediction

```bash
curl -X POST http://localhost:8001/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_id": 1,
    "sensor_data": {
      "equipment_id": 1,
      "timestamp": "2024-01-15T10:30:00",
      "temperature": 85.5,
      "vibration": 6.2,
      "pressure": 135.0,
      "humidity": 65.0,
      "voltage": 440.0,
      "current": 12.5,
      "rpm": 1750
    }
  }'
```

Response:
```json
{
  "failure_probability": 0.87,
  "predicted_failure_type": "bearing_failure",
  "confidence": 0.82,
  "status": "critical",
  "model_version": "v20240115_103000",
  "timestamp": "2024-01-15T10:30:05.123456"
}
```

### Example: Upload Historical Data

```bash
curl -X POST http://localhost:8001/api/data/upload \
  -F "file=@historical_data.csv"
```

CSV Format:
```csv
equipment_id,timestamp,temperature,vibration,pressure,humidity,voltage,current,rpm
1,2024-01-01 00:00:00,72.5,1.8,98.2,45.3,482.1,9.8,1820
1,2024-01-01 01:00:00,73.1,1.9,97.8,46.1,481.5,9.9,1815
```

### Retrain Model

```bash
curl -X POST http://localhost:8001/api/model/train \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_type": "centrifugal_pump",
    "days_back": 90,
    "model_type": "xgboost"
  }'
```

### Dashboard Summary

```bash
curl http://localhost:8001/api/dashboard/summary
```

Response:
```json
{
  "total_equipment": 5,
  "status_breakdown": {"healthy": 3, "warning": 1, "critical": 1},
  "average_failure_probability": 0.23,
  "model_version": "v20240115_103000",
  "model_accuracy": 0.92
}
```

## Model Details

### Features Used
- Temperature (°C)
- Vibration (mm/s)
- Pressure (PSI)
- Humidity (%)
- Voltage (V)
- Current (A)
- RPM

### Failure Types Detected
- `overheating` - Temperature anomalies
- `bearing_failure` - Vibration patterns
- `pressure_leak` - Pressure drops
- `electrical_fault` - Voltage/current anomalies

### Model Performance (Synthetic Data)
- **XGBoost**: ~92% accuracy, 0.95 ROC-AUC
- **LightGBM**: ~91% accuracy, 0.94 ROC-AUC
- **Random Forest**: ~89% accuracy, 0.92 ROC-AUC

## Project Structure

```
PredictX/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── models/              # Trained model artifacts
├── predictx.db          # SQLite database
└── README.md
```

## Monitoring

Prometheus metrics available at `/metrics`:

- `predictx_predictions_total` - Prediction count by result
- `predictx_prediction_latency_seconds` - Prediction latency histogram
- `predictx_model_accuracy` - Current model accuracy
- `predictx_active_alerts` - Active maintenance alerts

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t predictx .
docker run -p 8001:8001 --env-file .env predictx
```

### Kubernetes

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: predictx
spec:
  replicas: 3
  selector:
    matchLabels:
      app: predictx
  template:
    metadata:
      labels:
        app: predictx
    spec:
      containers:
      - name: predictx
        image: predictx:latest
        ports:
        - containerPort: 8001
        envFrom:
        - secretRef:
            name: predictx-secrets
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Run linting: `black . && isort . && flake8 .`
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*PredictX: Predict failures before they happen.*
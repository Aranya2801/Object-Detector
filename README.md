<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,12,20&height=220&section=header&text=🎯%20Object%20Detector&fontSize=72&fontColor=fff&animation=twinkling&fontAlignY=36&desc=Next-Generation%20AI%20Vision%20Platform&descAlignY=56&descAlign=50" width="100%"/>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/YOLOv12-Ready-00D4FF?style=for-the-badge&logo=opencv&logoColor=white"/></a>
  <a href="#"><img src="https://img.shields.io/badge/RT--DETR-Enabled-7C3AED?style=for-the-badge&logo=pytorch&logoColor=white"/></a>
  <a href="#"><img src="https://img.shields.io/badge/SAM%202-Integrated-059669?style=for-the-badge&logo=meta&logoColor=white"/></a>
  <a href="#"><img src="https://img.shields.io/badge/GPT--4o-Analyst-FF6B35?style=for-the-badge&logo=openai&logoColor=white"/></a>
  <a href="#"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge"/></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi"/>
  <img src="https://img.shields.io/badge/Next.js-14+-000000?style=flat-square&logo=nextdotjs"/>
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker"/>
  <img src="https://img.shields.io/badge/Kubernetes-Scalable-326CE5?style=flat-square&logo=kubernetes"/>
  <img src="https://img.shields.io/badge/CUDA-12.1+-76B900?style=flat-square&logo=nvidia"/>
  <img src="https://img.shields.io/github/stars/your-username/object-detector?style=flat-square&color=FFD700"/>
  <img src="https://img.shields.io/github/forks/your-username/object-detector?style=flat-square&color=4A90D9"/>
</p>

<h3>
  <em>"See Everything. Understand Everything. In Real Time."</em>
</h3>

<p align="center">
  Tesla Vision · Google Lens · Amazon Go · NVIDIA Metropolis — inspired AI vision platform.<br/>
  Production-grade object detection, tracking, analytics, and natural language search in one system.
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-api-docs">API</a> •
  <a href="#-datasets">Datasets</a> •
  <a href="#-deployment">Deployment</a> •
  <a href="#-research">Research</a>
</p>

</div>

---

## 📊 Platform Statistics

<div align="center">

| Metric | Value |
|--------|-------|
| 🎯 Detection Models | **5 SOTA (YOLOv12, v11, v10, YOLO-NAS, RT-DETR)** |
| 🔍 Multimodal AI | **CLIP · Florence-2 · Grounding DINO · SAM 2** |
| 📡 Camera Sources | **Webcam · RTSP · IP · Drone · CCTV** |
| 🤖 AI Analyst | **GPT-4o · Gemini Pro · Claude 3.5** |
| 🗄️ Databases | **PostgreSQL · Redis · Qdrant (vector)** |
| ⚡ Inference Speed | **< 8ms per frame (RTX 4090, YOLOv12n)** |
| 📱 Platforms | **Web · Mobile (Flutter) · Edge (Jetson)** |
| 🌐 API Endpoints | **32 production endpoints + WebSocket streams** |

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🎯 Core Detection
- **Multi-Model Inference** — YOLOv12, YOLOv11, YOLOv10, YOLO-NAS, RT-DETR with live model switching
- **Multi-Object Tracking** — DeepSORT + ByteTrack with persistent global IDs
- **Multi-Camera** — Webcam, RTSP streams, IP cameras, drone footage, CCTV
- **Smart Counting** — People, vehicles, animals, custom classes with real-time statistics
- **Zone Monitoring** — Draw danger zones, restricted areas, entry/exit lines with polygon editor

</td>
<td width="50%">

### 🧠 Intelligence Layer
- **Open Vocabulary Detection** — CLIP + Grounding DINO: detect any object by text prompt
- **Zero-Shot Detection** — Find objects never seen in training
- **Segment Anything (SAM 2)** — Precise instance segmentation on any object
- **Scene Understanding** — Florence-2 generates real-time captions and scene descriptions
- **Natural Language Search** — "Find all frames with red cars" via Qdrant vector search

</td>
</tr>
<tr>
<td width="50%">

### 🚨 Event Intelligence
- **Intrusion Detection** — Zone breach with configurable dwell-time threshold
- **Loitering Detection** — Person stationary > N seconds triggers alert
- **Crowd Formation** — Density heatmap + threshold-based crowd alert
- **Abandoned Objects** — Detect unattended bags/items with temporal analysis
- **Unusual Motion** — Optical flow anomaly detection

</td>
<td width="50%">

### 📊 Analytics & Reporting
- **Real-Time Dashboard** — Glassmorphism UI with live charts, heatmaps, KPIs
- **AI Analyst** — GPT-4o/Gemini answers: *"What happened in camera 3 at 2pm?"*
- **Automated Reports** — PDF/CSV exports, scheduled email delivery
- **OCR / LPR** — License plate reading, document OCR via PaddleOCR + EasyOCR
- **Face Module** — Blur/pixelate faces for privacy compliance (GDPR)

</td>
</tr>
<tr>
<td width="50%">

### ⚙️ Production Engineering
- **FastAPI Backend** — Async, WebSocket streams, JWT + OAuth2, RBAC
- **Next.js 14 Frontend** — App Router, Framer Motion animations, ShadCN UI
- **Kafka + Celery** — High-throughput frame processing pipeline
- **MLflow + DVC** — Experiment tracking, model versioning, evaluation
- **Prometheus + Grafana** — Real-time monitoring and alerting

</td>
<td width="50%">

### 🌐 Deployment
- **Docker Compose** — One-command local deployment
- **Kubernetes** — HPA autoscaling, GPU node support, health checks
- **Edge AI** — NVIDIA Jetson, Raspberry Pi, Coral Edge TPU guides
- **ONNX Runtime** — Optimized CPU/GPU inference, TensorRT support
- **CI/CD** — GitHub Actions: lint → test → build → Trivy scan → deploy

</td>
</tr>
</table>

---

## 🏛️ Architecture

```mermaid
graph TB
    subgraph "Inputs"
        W[Webcam] & R[RTSP/IP Cam] & D[Drone] & UP[File Upload]
    end

    subgraph "API Gateway"
        NGINX[Nginx] --> AUTH[JWT Auth]
        AUTH --> WS[WebSocket Hub]
        AUTH --> REST[REST API]
    end

    subgraph "Detection Engine"
        YOLO[YOLOv12/11/10] & RTDETR[RT-DETR] & NAS[YOLO-NAS]
        ENS[Model Router]
        YOLO & RTDETR & NAS --> ENS
    end

    subgraph "Intelligence"
        TRACK[DeepSORT + ByteTrack]
        ZONE[Zone Monitor]
        OCR[PaddleOCR / EasyOCR]
        CLIP_M[CLIP + Grounding DINO]
        SAM[SAM 2 Segmentation]
        SCENE[Florence-2 Captions]
        LLM[GPT-4o / Gemini Analyst]
    end

    subgraph "Storage"
        PG[(PostgreSQL)]
        RD[(Redis)]
        QD[(Qdrant Vectors)]
        S3[(MinIO / S3)]
    end

    subgraph "Frontend"
        DASH[Dashboard]
        LIVE[Live Detection]
        ANAL[Analytics]
        ASSIST[AI Assistant]
    end

    W & R & D & UP --> NGINX
    REST --> ENS
    ENS --> TRACK --> ZONE --> PG
    ENS --> OCR --> QD
    ENS --> CLIP_M --> QD
    ENS --> SCENE --> LLM
    WS --> LIVE
    PG --> DASH & ANAL
    LLM --> ASSIST
```

---

## 🚀 Quick Start

### Option 1: Docker (Recommended — 2 minutes)

```bash
# Clone
git clone https://github.com/your-username/object-detector.git
cd object-detector

# Configure
cp .env.example .env
# Edit .env — add your OpenAI/Gemini key (optional for basic detection)

# Launch everything
docker compose up -d

# Verify
curl http://localhost:8000/health

# Open
open http://localhost:3000          # Dashboard
open http://localhost:8000/docs     # API Swagger
open http://localhost:3001          # Grafana (admin/detector)
```

### Option 2: Local Development

```bash
# Backend
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m app.main

# Frontend (new terminal)
cd frontend
npm install && npm run dev

# Worker (new terminal)
cd backend
celery -A app.worker.celery_app worker --loglevel=info
```

### Option 3: Quick Detection (Python SDK)

```python
from object_detector import DetectorClient

client = DetectorClient("http://localhost:8000", api_key="your-key")

# Detect from image
result = client.detect(
    image="path/to/image.jpg",
    model="yolov12",
    confidence=0.5,
    classes=["person", "car", "truck"]
)

for obj in result.detections:
    print(f"{obj.class_name}: {obj.confidence:.2%} @ {obj.bbox}")

# Natural language search
frames = client.search("Find all frames with abandoned bags")

# Ask AI analyst
answer = client.ask("How many people passed camera 1 between 9am and 11am?")
```

---

## 🎥 Camera Configuration

```yaml
# cameras.yaml
cameras:
  - id: cam_01
    name: "Main Entrance"
    source: "rtsp://admin:pass@192.168.1.100:554/stream1"
    fps_limit: 15
    model: yolov12
    zones:
      - name: "Restricted Zone"
        type: danger
        polygon: [[100,100],[300,100],[300,300],[100,300]]
        alert_on_enter: true

  - id: cam_02
    name: "Parking Lot"
    source: 0  # webcam
    model: yolov12
    counting:
      classes: [car, truck, motorcycle]
      line: [[0, 400], [1280, 400]]

  - id: cam_drone
    name: "Aerial View"
    source: "rtsp://192.168.1.200:8554/drone"
    model: yolo_nas_l
    tracking: bytetrack
```

---

## 🔌 API Documentation

### Base URL: `http://localhost:8000/api/v1`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/detect/image` | POST | Single image detection |
| `/detect/video` | POST | Video file analysis |
| `/detect/stream` | WS | Real-time WebSocket stream |
| `/detect/open-vocab` | POST | Text-prompted open vocabulary |
| `/track/{camera_id}` | WS | Live tracking stream |
| `/search` | POST | Natural language frame search |
| `/analyst/ask` | POST | AI analyst Q&A |
| `/events` | GET | List detection events |
| `/zones` | POST/GET | Zone management |
| `/cameras` | POST/GET | Camera management |
| `/analytics/heatmap` | GET | Object density heatmap |
| `/analytics/counts` | GET | Object count time series |
| `/reports/generate` | POST | Generate PDF/CSV report |
| `/ocr/image` | POST | OCR on image region |
| `/ocr/license-plate` | POST | License plate recognition |
| `/models/list` | GET | Available models |
| `/models/switch` | POST | Switch active model |
| `/health` | GET | System health |
| `/metrics` | GET | Prometheus metrics |

### Example: Open Vocabulary Detection

```python
import httpx

async def detect_open_vocab(image_path: str, prompt: str):
    async with httpx.AsyncClient() as client:
        with open(image_path, "rb") as f:
            response = await client.post(
                "http://localhost:8000/api/v1/detect/open-vocab",
                files={"image": f},
                data={
                    "prompt": prompt,
                    "model": "grounding_dino",
                    "threshold": 0.3
                },
                headers={"Authorization": "Bearer YOUR_TOKEN"}
            )
    return response.json()

# Usage:
result = await detect_open_vocab("scene.jpg", "blue backpack near door")
# Returns: [{bbox, score, label, segmentation_mask}]
```

### WebSocket Stream

```javascript
const ws = new WebSocket("ws://localhost:8000/api/v1/detect/stream");

ws.onopen = () => {
  ws.send(JSON.stringify({
    camera_id: "cam_01",
    model: "yolov12",
    tracking: true,
    zones: true,
    token: "Bearer YOUR_JWT"
  }));
};

ws.onmessage = (event) => {
  const frame = JSON.parse(event.data);
  // frame: { timestamp, detections, tracks, zone_alerts, counts, annotated_frame_b64 }
  renderDetections(frame);
};
```

---

## 📦 Datasets

| Dataset | Classes | Images | Task | License |
|---------|---------|--------|------|---------|
| [COCO 2017](https://cocodataset.org/#download) | 80 | 330K | Detection + Segmentation | CC BY 4.0 |
| [Open Images v7](https://storage.googleapis.com/openimages/web/download_v7.html) | 600 | 9M | Detection + Relations | CC BY 4.0 |
| [Objects365](https://www.objects365.org/download.html) | 365 | 2M | Detection | Research only |
| [VisDrone 2019](https://github.com/VisDrone/VisDrone-Dataset) | 10 | 288K | Drone detection | Research |
| [CrowdHuman](https://www.crowdhuman.org/) | 2 | 24K | Person detection | Research |
| [WiderFace](http://shuoyang1213.me/WIDERFACE/) | 1 | 32K | Face detection | Research |
| [License Plates](https://universe.roboflow.com/search?q=license+plate) | 1 | 50K+ | LPR | Various |

```bash
# Auto-download all datasets
python scripts/download_datasets.py --all --output data/

# Specific dataset
python scripts/download_datasets.py --dataset coco --split train,val
```

---

## 🏋️ Model Training

```bash
# Fine-tune YOLOv12 on custom data
python training/train.py \
  --model yolov12n \
  --data training/configs/custom.yaml \
  --epochs 100 \
  --batch 32 \
  --imgsz 640 \
  --device 0 \
  --project runs/train \
  --name custom_v1

# Evaluate
python training/evaluate.py \
  --model runs/train/custom_v1/weights/best.pt \
  --data training/configs/custom.yaml \
  --split test

# Export to ONNX + TensorRT
python scripts/export_model.py \
  --weights runs/train/custom_v1/weights/best.pt \
  --format onnx tensorrt \
  --optimize
```

---

## ☁️ Deployment

### Kubernetes
```bash
kubectl apply -f deployment/kubernetes/
kubectl get pods -n object-detector
```

### Edge (Jetson Orin)
```bash
# Flash JetPack 6.0, then:
./deployment/edge/setup_jetson.sh
docker compose -f deployment/edge/docker-compose.edge.yml up -d
```

### AWS ECS / GCP Cloud Run
```bash
cd deployment/terraform/aws
terraform init && terraform apply
```

---

## 📱 Mobile App (Flutter)

```bash
cd mobile
flutter pub get
flutter run                  # Development
flutter build apk --release  # Android
flutter build ios --release  # iOS
```

---

## 🧪 Testing

```bash
make test              # Full suite
make test-unit         # Unit tests
make test-integration  # Integration tests
pytest tests/ -v --cov=app --cov-report=html
```

---

## 🔭 Roadmap

| Version | Feature |
|---------|---------|
| v2.1 | 3D object detection (PointCloud) |
| v2.2 | Re-identification across cameras |
| v2.3 | Action recognition (SlowFast) |
| v3.0 | Video Foundation Model (VideoMAE) |
| v3.1 | Federated edge learning |

---

## 📄 Citation

```bibtex
@software{objectdetector2024,
  title   = {Object Detector: Next-Generation AI Vision Platform},
  author  = {Your Name},
  year    = {2024},
  url     = {https://github.com/your-username/object-detector},
  version = {2.0.0}
}
```

---

## 📜 License

Apache 2.0 — see [LICENSE](LICENSE)

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,12,20&height=100&section=footer" width="100%"/>
</div>

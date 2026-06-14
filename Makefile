.PHONY: help dev test lint docker-up docker-down train

help:
	@echo "Object Detector — Commands"
	@echo "  make dev          Start API in dev mode"
	@echo "  make docker-up    Launch full stack"
	@echo "  make docker-down  Stop all services"
	@echo "  make test         Run test suite"
	@echo "  make lint         Lint code"
	@echo "  make train        Train YOLOv12n"
	@echo "  make download     Download COCO mini dataset"

dev:
	cd backend && PYTHONPATH=. uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

docker-up:
	docker compose up -d
	@echo "API:       http://localhost:8000/docs"
	@echo "Frontend:  http://localhost:3000"
	@echo "Grafana:   http://localhost:3001"
	@echo "MLflow:    http://localhost:5000"
	@echo "MinIO:     http://localhost:9001"

docker-down:
	docker compose down

docker-gpu:
	docker compose --profile gpu up -d

test:
	cd backend && pytest tests/ -v --cov=app --cov-report=html

lint:
	cd backend && ruff check app/ && black --check app/

train:
	python training/train.py --model yolov12n --data training/configs/coco.yaml --epochs 100

download:
	python scripts/download_datasets.py --dataset coco_mini

benchmark:
	python scripts/benchmark.py --model yolov12n --iterations 100

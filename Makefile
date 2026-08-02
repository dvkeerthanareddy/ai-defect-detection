# Convenience targets. `make all` takes a downloaded dataset to a trained,
# evaluated pair of models.

PYTHON ?= .venv/bin/python

.PHONY: help setup data prepare train train-detector evaluate seed web app test clean all

help:
	@echo "setup          create .venv and install requirements"
	@echo "data           download NEU-DET into data/raw"
	@echo "prepare        build train/val/test splits + YOLO labels"
	@echo "train          train the classification CNN"
	@echo "train-detector train the YOLOv8 detector"
	@echo "evaluate       score the classifier on the test split"
	@echo "seed           create the web database and demo accounts"
	@echo "web            run the FastAPI platform (http://127.0.0.1:8000)"
	@echo "app            launch the Streamlit console (internal ML tool)"
	@echo "test           run unit tests"
	@echo "all            data -> prepare -> train -> evaluate"

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_dataset.py

prepare:
	$(PYTHON) -m src.prepare_data
	$(PYTHON) -m src.prepare_yolo

train:
	$(PYTHON) -m src.train_classifier

train-detector:
	$(PYTHON) -m src.train_detector

evaluate:
	$(PYTHON) -m src.evaluate
	$(PYTHON) scripts/check_leakage.py
	$(PYTHON) scripts/render_results.py

web:
	$(PYTHON) -m uvicorn web.main:app --reload

seed:
	$(PYTHON) -m web.seed

app:
	$(PYTHON) -m streamlit run app/app.py

test:
	$(PYTHON) -m pytest tests/ -v || $(PYTHON) tests/test_pipeline.py

clean:
	rm -rf data/processed data/yolo reports/figures/*.png reports/metrics/*.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

all: data prepare train evaluate

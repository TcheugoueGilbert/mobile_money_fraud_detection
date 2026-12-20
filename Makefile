PY ?= python
export PYTHONPATH := src
DATA ?= data/PS_20174392719_1491204439457_log.csv

install:      ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt
prepare:      ## filter the raw CSV and cache it as parquet
	$(PY) -m momofraud prepare --data $(DATA)
analyze:      ## time-series analysis figures
	$(PY) -m momofraud analyze --data $(DATA)
train:        ## train, evaluate, write model + metrics + figures
	$(PY) -m momofraud train --data $(DATA)
simulate:     ## replay the test period through the real-time scorer
	$(PY) -m momofraud simulate --data $(DATA)
dashboard:    ## build reports/dashboard.html
	$(PY) -m momofraud dashboard
all:          ## full pipeline
	$(PY) -m momofraud all --data $(DATA)
serve:        ## start the API on :8000
	$(PY) -m uvicorn momofraud.api:app --host 0.0.0.0 --port 8000
test:
	$(PY) -m pytest -q
docker:
	docker build -t momo-fraud-api . && docker run --rm -p 8000:8000 momo-fraud-api

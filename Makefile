.PHONY: install run test lint docker-build docker-up docker-down clean help

# ── Variables ──────────────────────────────────────────────────────────
PYTHON := python3
PIP    := pip3
PORT   := 8000

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Development ────────────────────────────────────────────────────────
install: ## Install all Python dependencies
	$(PIP) install -r requirements.txt --break-system-packages

run: ## Start the API server (development mode)
	$(PYTHON) main.py --host 0.0.0.0 --port $(PORT) --reload

run-prod: ## Start the API server (production mode, 4 workers)
	$(PYTHON) main.py --host 0.0.0.0 --port $(PORT) --workers 4

dashboard: ## Serve the dashboard on port 3000
	cd dashboard && $(PYTHON) -m http.server 3000

# ── Testing ────────────────────────────────────────────────────────────
test: ## Run the full test suite
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	$(PYTHON) -m pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

test-fast: ## Run tests without verbose output
	$(PYTHON) -m pytest tests/ -q

# ── Smoke test against live server ────────────────────────────────────
smoke: ## Quick smoke test against running server (requires server up)
	@echo "Testing health endpoint..."
	@curl -sf http://localhost:$(PORT)/health | python3 -m json.tool
	@echo "\nTesting status endpoint..."
	@curl -sf http://localhost:$(PORT)/api/v1/status | python3 -m json.tool | head -30
	@echo "\nTesting anomalies endpoint..."
	@curl -sf "http://localhost:$(PORT)/api/v1/anomalies?limit=3" | python3 -m json.tool | head -40
	@echo "\nSmoke test passed!"

analyze-sample: ## Submit a sample transaction for on-demand analysis
	@curl -sf -X POST http://localhost:$(PORT)/api/v1/analyze \
		-H "Content-Type: application/json" \
		-d '{"from_address":"0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045","to_address":"0x7a250d5630b4cf539739df2c5dacb4c659f2488d","value_wei":50000000000000000000,"gas":2000000,"gas_price":500000000000,"nonce":1}' \
		| python3 -m json.tool

# ── Code quality ───────────────────────────────────────────────────────
lint: ## Lint source code with flake8
	$(PYTHON) -m flake8 src/ config/ --max-line-length=100 --ignore=E402,W503

format: ## Format source code with black
	$(PYTHON) -m black src/ config/ tests/ --line-length=100

# ── Docker ─────────────────────────────────────────────────────────────
docker-build: ## Build Docker image
	docker build -t ai-fraud-detector:latest .

docker-up: ## Start full stack with Docker Compose
	docker-compose up -d
	@echo "API running at: http://localhost:8000"
	@echo "Dashboard at:  http://localhost:3000"
	@echo "API Docs at:   http://localhost:8000/docs"

docker-down: ## Stop Docker Compose stack
	docker-compose down

docker-logs: ## Tail Docker Compose logs
	docker-compose logs -f fraud-detector

# ── Cleanup ────────────────────────────────────────────────────────────
clean: ## Remove generated files
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache/ .coverage htmlcov/ dist/ build/ *.egg-info/
	rm -rf logs/*.log models/saved/*.joblib

clean-models: ## Remove saved model files only
	rm -rf models/saved/*.joblib
	@echo "Model files removed. Will retrain on next start."

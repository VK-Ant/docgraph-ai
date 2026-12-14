$ErrorActionPreference = "Stop"
python -m compileall -q api app.py benchmark.py config.py context_engineering.py extraction graph ingestion llm observability retrieval
if ($LASTEXITCODE -ne 0) { throw "Python compilation check failed." }
python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Pytest failed." }

python := "/opt/anaconda3/bin/python3"

default:
    @just --list

# Start Streamlit demo UI
demo:
    streamlit run demo.py

# Start FastAPI server (35+ endpoints)
api:
    {{python}} api.py

# Open Trogon TUI to browse all CLI commands
tui:
    {{python}} main.py tui

# Ingest documents from ./docs
ingest path="./docs":
    {{python}} main.py ingest --path {{path}}

# Query the RAG system
query question:
    {{python}} main.py query --question "{{question}}"

# Adaptive RAG query
adaptive question:
    {{python}} main.py adaptive --question "{{question}}"

# Run GraphRAG global query
global question:
    {{python}} main.py graph global-query --question "{{question}}"

# GraphRAG stats
graph-stats:
    {{python}} main.py graph stats

# Run benchmark suite
benchmark:
    {{python}} scripts/benchmark_suite.py

# Run eval
eval:
    {{python}} main.py eval

# Feedback stats
feedback:
    {{python}} main.py feedback stats

# Security audit
security:
    {{python}} main.py security audit

# Lint
lint:
    ruff check . && ruff format --check .

# Format
fmt:
    ruff format . && echo "formatted"

# Backup project
save:
    bash backup.sh

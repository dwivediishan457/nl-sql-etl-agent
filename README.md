# NL-to-SQL & ETL Agent

A natural-language to SQL and automated Excel/CSV ETL agent built with LangGraph, local Ollama, and MySQL. Converts plain-English questions into SQL queries and streamlines tabular data ingestion locally.

> **Demo / Data Notice:** This repository uses placeholder `.env.example` configuration and expects synthetic/demo data. No real databases or credentials are included.

## Tech Stack
- **Orchestration:** LangGraph
- **LLM Runtime:** Local Ollama
- **Database:** MySQL
- **Language:** Python

## Project Structure
```text
nl-sql-etl-agent/
├── .env.example
├── .gitignore
├── mysql_agent.py
└── requirements.txt
```

## Quick Start
```bash
git clone https://github.com/dwivediishan457/nl-sql-etl-agent.git
cd nl-sql-etl-agent
pip install -r requirements.txt
cp .env.example .env
python mysql_agent.py
```

## Status
Local portfolio prototype intended for use with a local MySQL instance and Ollama.

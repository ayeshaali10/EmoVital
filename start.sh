#!/bin/bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 &
streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0

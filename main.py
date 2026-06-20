#!/usr/bin/env python3
"""
AI Fraud Detection System — Entry Point
=========================================
Launches the FastAPI server which internally starts the blockchain
ingestion + ML detection pipeline as a background task.

Usage:
    python main.py                    # Start with defaults
    python main.py --host 0.0.0.0    # Bind to all interfaces
    python main.py --port 8080       # Custom port
    python main.py --reload          # Dev mode (auto-reload)
"""
import argparse
import sys
import uvicorn
from config.settings import config
from src.utils.logging import setup_logging

# Ensure stdout and stderr use UTF-8 encoding on Windows/other platforms to avoid UnicodeEncodeError
if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr is not None and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

setup_logging()


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Fraud Detection System — Ethereum On-Chain Anomaly Detection"
    )
    parser.add_argument("--host", default=config.api.host, help="Bind host")
    parser.add_argument("--port", type=int, default=config.api.port, help="Bind port")
    parser.add_argument("--workers", type=int, default=1, help="Uvicorn workers")
    parser.add_argument("--reload", action="store_true", help="Auto-reload (dev only)")
    parser.add_argument("--log-level", default="info", help="Log level")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"""
╔══════════════════════════════════════════════════════╗
║     AI Fraud Detection — Ethereum On-Chain Anomaly   ║
║     Detection System v1.0.0                          ║
╠══════════════════════════════════════════════════════╣
║  API:       http://{args.host}:{args.port}           
║  Docs:      http://{args.host}:{args.port}/docs      
║  Dashboard: http://{args.host}:{args.port}/api/v1/dashboard/summary
╚══════════════════════════════════════════════════════╝
""")
    uvicorn.run(
        "src.api.server:app",
        host=args.host,
        port=args.port,
        workers=args.workers if not args.reload else 1,
        reload=args.reload,
        log_level=args.log_level,
    )

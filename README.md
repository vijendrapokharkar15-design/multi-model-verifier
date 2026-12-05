# Multi-Model Verifier

A chief agent drafts an answer, a researcher gathers cited evidence, and an independent auditor on a different provider checks it. Built as a 3-4 day MVP.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then paste your keys into .env
python scripts\check_models.py
```

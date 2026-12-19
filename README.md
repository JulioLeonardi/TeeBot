# TeeBot

## Setup

Python 3.12:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
```

## Tests

```bash
python -m pytest tests --ignore=tests/club_extract_single.py --ignore=tests/keypoint_sanity.py
```

The two ignored files are manual scripts that need local model weights.

# Setup Guide

## Virtual Environment Setup

A virtual environment has been created for this project. Follow these steps to activate it:

### Windows (PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### Windows (Command Prompt)
```cmd
venv\Scripts\activate.bat
```

### Linux/Mac
```bash
source venv/bin/activate
```

## Installation

All dependencies have been installed. If you need to reinstall:

```bash
pip install -r requirements.txt
```

## Verify Installation

Test that everything is working:

```bash
python -c "from utils import VRPInstance; from data_generator import generate_synthetic_instance; print('Setup successful!')"
```

## Quick Start

Once the environment is activated:

```bash
# Run example
python example.py

# Run main experiment
python main.py --customers 50
```

## Deactivate Environment

When you're done working:

```bash
deactivate
```


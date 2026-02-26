# ASD Clinical Diagnostic System

A machine learning‑based tool to assist in ASD screening using voice recordings.  
Clinicians can upload a `.wav` file along with child details and receive a downloadable PDF report.

## Features

- Clean, professional web interface (Flask)
- Accepts child name, age, gender, and audio file
- Uses pre‑trained ensemble model (from `asd_model_bundle.joblib`)
- Generates detailed PDF report with verdict, confidence, and ensemble votes
- Secure: uploaded files are deleted after analysis

## Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/asd-clinic-diagnostic.git
   cd asd-clinic-diagnostic
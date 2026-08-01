# TalentAI Smart Hiring Platform

TalentAI is an AI-powered recruiting assistant that helps recruiters review candidate resumes more efficiently. It indexes PDF resumes, matches them against job descriptions, generates AI summaries, and supports a conversational recruiter assistant using resume context.

## Features

- Upload and index resume PDFs from the data folder
- Semantic candidate matching using ChromaDB and Mistral embeddings
- AI-generated executive summaries for selected candidates
- RAG-based recruiter chat assistant powered by Mistral AI
- Simple web interface built with Streamlit

## Tech Stack

- Backend: FastAPI + Uvicorn
- Frontend: Streamlit
- Vector database: ChromaDB
- AI services: Mistral AI SDK
- PDF parsing: PyPDF

## Project Structure

```text
smart-hiring-platform/
│
├── backend.py            # FastAPI backend and AI logic
├── frontend.py           # Streamlit user interface
├── requirements.txt      # Python dependencies
├── data/                 # Folder containing resume PDFs
├── vectorstore/          # Persistent ChromaDB storage
├── .env                  # Environment variables (API key)
└── README.md             # Project documentation
```

## Prerequisites

- Python 3.10+ recommended
- Internet access for Mistral API calls
- A valid Mistral API key

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv myenv
myenv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create a .env file in the project root with your Mistral key:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

4. Place one or more resume PDFs inside the data folder.

## Running the Application

### Start the backend

```powershell
uvicorn backend:app --reload --port 8000
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

### Start the frontend

Open a second terminal and run:

```powershell
streamlit run frontend.py
```

The UI will open at:

```text
http://localhost:8501
```

## How It Works

1. The backend scans PDF files in the data folder.
2. It extracts text from each resume.
3. Resume content is indexed into ChromaDB using embeddings.
4. The frontend lets recruiters:
   - match candidates against a job description
   - generate summaries for selected candidates
   - ask questions about candidates using AI

## API Endpoints

The backend exposes these main endpoints:

- POST /index-resumes - Re-index resumes from the data folder
- GET /candidates - List indexed candidates
- POST /match-candidates - Match candidates to a job description
- POST /candidate-summary - Generate a summary for a candidate
- POST /chat - Ask AI questions about candidates

## Notes

- The backend must be running before using the Streamlit frontend.
- If the MISTRAL_API_KEY is missing or invalid, the app will fail to start properly.
- The first startup will index all PDFs found in the data folder.

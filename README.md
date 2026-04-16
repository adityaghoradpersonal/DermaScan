# Skin Lesion Classification Project

This project consists of two main parts:
1. **Python Backend**: A FastAPI server running the PyTorch deep learning model (`newapi.py`).
2. **React Frontend**: A Vite-based web application interface (`frontend/` directory).

To run the application locally, you will need to open **two separate terminal windows** and start both servers simultaneously.

## Prerequisites

- Python 3.8+ installed
- Node.js and npm installed

---

## 1. Starting the Backend API

Open your first terminal window and navigate to the root folder of the project:

Install the required Python dependencies:
```bash
pip install -r backend/requirements.txt
```

Start the FastAPI application:
```bash
python backend/newapi.py
```

> **Note:** The backend server will start running. It generally operates on `http://127.0.0.1:8000`. Leave this terminal open and running.

---

## 2. Starting the Frontend App

Open a second, **new** terminal window and navigate into the `frontend` directory:

```bash
cd frontend
```

Install the required Node dependencies:
```bash
npm install
```

Start the Vite development server:
```bash
npm run dev
```

> **Note:** The terminal will display a local URL (typically `http://localhost:5173`). Ctrl+Click or copy-paste this link into your web browser to access the application.

---

## 3. Notes on Re-training the Model

The `data/` folder containing the raw dataset is excluded from version control via `.gitignore` because it is too large. 

**If you ever clone this repo to a brand new computer**, your `data/` folder won't be there. If you wish to re-train the model, you will simply need to:
1. Recreate the `data/` folder in the root directory.
2. Re-download the HAM10000 image parts and place them inside.

*(Standard ML practice: raw datasets are ignored, and only code/final weights are pushed to GitHub!)*

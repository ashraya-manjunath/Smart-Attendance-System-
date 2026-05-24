# 🎓 Smart Attendance System (FaceNet AI & MySQL)

Smart Attendance System is a modern, premium, and real-time face recognition attendance tracker. It leverages **FaceNet (InceptionResnetV1)** for highly accurate 512-dimension face embedding generation, **OpenCV** for low-latency video feed processing, **MySQL** for robust data persistence, and a beautiful **Streamlit** dashboard for daily analytics, face registration, and SMS alerting via **Twilio**.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[🎥 Webcam / Live Camera Feed] -->|Capture Frames| B[🤖 OpenCV / MTCNN Face Detector]
    B -->|Crop Faces| C[🧠 FaceNet Feature Extractor]
    C -->|512-D Embedding Vector| D[⚖️ Similarity Recognizer]
    E[(🗄️ MySQL Database)] -->|Load Known Face Vectors| D
    D -->|Compare & Match| F{Match Found?}
    F -->|Yes| G[💾 Mark Attendance in DB]
    F -->|Yes| H[📱 Twilio SMS Notification]
    F -->|No| I[⚠️ Alert Unknown Face]
    
    J[📊 Streamlit Web Dashboard] -->|View Analytics & Charting| E
    J -->|Register New Face Images| E
    J -->|Trigger Bulk SMS Warnings| H
```

---

## ✨ Core Features

*   **🎥 Real-Time Desktop Face Recognition**: A fast, desktop-integrated OpenCV window (`app/main.py`) that captures your local webcam stream, detects faces via MTCNN/Haar-Cascades, and identifies students dynamically.
*   **📊 Sleek Analytical Dashboard**: A beautifully designed dark-mode web application built with Streamlit (`app/dashboard.py`) featuring rich components:
    *   **📅 Daily Records**: Filter and download CSV exports by specific dates or custom ranges.
    *   **📈 Analytics & Charts**: Modern Plotly-powered monthly trends and day-of-week attendance distributions.
    *   **👤 Enrolled Roster**: Summary metric cards of the top attender and registered individuals.
    *   **👥 Register Face**: Easily register new students by capturing multiple shots from a live camera stream or uploading existing photos.
    *   **🚨 Alert Center**: Detect low-attendance students under a custom threshold and dispatch bulk SMS alerts.
*   **📱 Automatic Twilio SMS Alerts**: Dispatches a confirmation message automatically when a student is checked in, and a warning SMS to teachers/guardians for students with low attendance.
*   **🗄️ Database Session Cooldowns**: Incorporates intelligent duplicate checking to prevent spamming the database with multiple records during a single session.

---

## 🛠️ Tech Stack

*   **AI/ML Core**: PyTorch, FaceNet-PyTorch (InceptionResnetV1), MTCNN, OpenCV, Pillow
*   **Frontend Dashboard**: Streamlit, Plotly Express, Plotly Graph Objects, HTML5/CSS3 Custom Styling
*   **Data Science**: Pandas, NumPy
*   **Backend/Integrations**: MySQL, mysql-connector-python, Twilio SMS API, Python-dotenv

---

## 📁 Project Directory Structure

```text
├── app/
│   ├── dashboard.py         # Streamlit Web Application (Frontend)
│   └── main.py              # OpenCV Desktop Live Cam App (Backend Service)
├── data/
│   └── known_faces/         # Enrolled student face image directories (grouped by name)
├── database/
│   └── db.py                # MySQL Connector Wrapper (CRUD Actions & Schema creation)
├── utils/
│   ├── eval_threshold.py    # Math module for optimizing/suggesting recognition strictness
│   ├── face_loader.py       # Helper for reading local face database and caching embeddings
│   ├── notify.py            # Twilio REST API SMS Dispatcher
│   └── recognition.py       # Detection pipeline and Cosine Similarity recognition math
├── scripts/
│   ├── create_test_face.py  # Diagnostic utility to create fake face image files
│   └── export_attendance.py # Export database rows straight into csv files
├── .env                     # Local Environment credentials (host, db user, passwords, API tokens)
├── .gitignore               # Excludes python temp files, local credentials, and large weights
├── check_db.py              # Console verification script for database connections
├── config.py                # Centralized python configuration parser
├── requirements.txt         # Project python package list
└── seed_data.py             # Mock data seeder script to populate charts for test runs
```

---

## 🚀 Setup & Installation Guide

### 1. Prerequisites
- **Python**: Ensure you have Python `3.10` or newer installed.
- **MySQL Server**: Installed and running locally on port `3306`.

### 2. Clone the Repository and Navigate In
```bash
git clone <repository-url>
cd "SMART ATTENDENCE"
```

### 3. Set Up Virtual Environment & Dependencies
We use a virtual environment `venv` to keep packages isolated and clean:
```powershell
# Create the virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 4. Database Setup
Make sure your MySQL database is initialized. You can verify and auto-initialize the database and table schemas by running:
```bash
python check_db.py
```
*(If the database `smart_attendance` does not exist, it will be automatically created, and the `attendance` table will be set up).*

### 5. Configure Credentials (`.env`)
Create a `.env` file in the project root directory and fill in your MySQL credentials and Twilio SMS configuration:
```env
# ── MySQL Configuration ──
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=YOUR_MYSQL_PASSWORD  # (e.g. root123)
DB_NAME=smart_attendance

# ── Twilio Configuration ──
TWILIO_ACCOUNT_SID=YOUR_ACCOUNT_SID
TWILIO_AUTH_TOKEN=YOUR_AUTH_TOKEN
TWILIO_FROM_NUMBER=YOUR_TWILIO_PHONE_NUMBER
TWILIO_TO_NUMBER=YOUR_RECEIVER_PHONE_NUMBER
```

---

## 🏃 Running the Application

To run the full suite, you need to launch both the **Web Dashboard** and the **Camera Recognition service**.

### 📈 Start the Frontend Dashboard
Run this command to boot the Streamlit Web Application:
```bash
streamlit run app/dashboard.py
```
The console will print the local URL: **`http://localhost:8501`**. Open this address in your web browser.

### 🎥 Start the Real-Time Webcam Backend
Run this command in a new terminal window to launch the desktop camera recognition window:
```bash
python app/main.py
```
- A window labeled **"Smart Attendance - Camera Feed"** will pop up on your display.
- To exit the webcam feed, click inside the window and press **`q`** or **`ESC`**.

---

## ⚙️ Performance Tuning

- Adjust **Match Strictness** in the Streamlit Sidebar. Lower values (like `0.6`) require stricter matches, while higher values are more permissive.
- If you add new photos or register new people, click **"Finalize & Train AI"** on the registration tab to recompute face vector embeddings immediately.

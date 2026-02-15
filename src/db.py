import sqlite3
import pandas as pd
from datetime import datetime
from pathlib import Path

# Database path
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "medical_app.db"

def init_db():
    """Initialize the SQLite database with patients and users tables."""
    # Ensure data directory exists
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Patients table
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            name TEXT,
            age INTEGER,
            gender TEXT,
            symptoms TEXT,
            risk_level TEXT,
            department TEXT,
            assigned_doctor_id TEXT,
            priority_timestamp DATETIME,
            status TEXT DEFAULT 'waiting', -- waiting, seen, discharged
            triage_data TEXT -- JSON string of full triage details if needed
        )
    ''')
    
    # Users table (Pre-seeded for demo)
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            role TEXT, -- 'patient' or 'doctor'
            department TEXT,
            full_name TEXT,
            experience_level INTEGER DEFAULT 3, -- 1-5 for doctors, NULL for patients
            password_hash TEXT, -- Simple password storage (demo only - use proper hashing in production)
            email TEXT
        )
    ''')
    
    # Seed users if empty
    c.execute("SELECT count(*) FROM users")
    if c.fetchone()[0] == 0:
        seed_users = [
            ('doctor1', 'doctor', 'Cardiology', 'Dr. Strange', 5, 'demo', 'strange@hospital.com'),
            ('doctor2', 'doctor', 'Emergency', 'Dr. House', 4, 'demo', 'house@hospital.com'),
            ('doctor3', 'doctor', 'General', 'Dr. Who', 3, 'demo', 'who@hospital.com')
        ]
        c.executemany("INSERT INTO users VALUES (?,?,?,?,?,?,?)", seed_users)
        
    conn.commit()
    conn.close()

def add_patient(patient_data):
    """Add a new patient record."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Ensure all keys exist with defaults
    keys = ['id', 'name', 'age', 'gender', 'symptoms', 'risk_level', 'department', 
            'assigned_doctor_id', 'priority_timestamp', 'triage_data']
    
    values = [patient_data.get(k) for k in keys]
    
    c.execute(f'''
        INSERT OR REPLACE INTO patients ({", ".join(keys)})
        VALUES ({", ".join(["?"] * len(keys))})
    ''', values)
    
    conn.commit()
    conn.close()

def get_patients_for_doctor(doctor_id):
    """Get patients assigned to a specific doctor and are still waiting or seen."""
    conn = sqlite3.connect(DB_PATH)
    # Return as list of dicts
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM patients WHERE assigned_doctor_id = ? AND status != 'discharged' ORDER BY priority_timestamp DESC", (doctor_id,))
    rows = c.fetchall()
    
    patients = [dict(row) for row in rows]
    conn.close()
    return patients

def get_patient_history_for_doctor(doctor_id):
    """Get all patients ever assigned to a specific doctor (history)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM patients WHERE assigned_doctor_id = ? ORDER BY priority_timestamp DESC", (doctor_id,))
    rows = c.fetchall()
    
    patients = [dict(row) for row in rows]
    conn.close()
    return patients

def get_all_patients_queue():
    """Get all patients for the nurse/global view."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM patients WHERE status != 'discharged' ORDER BY priority_timestamp DESC")
    rows = c.fetchall()
    
    patients = [dict(row) for row in rows]
    conn.close()
    return patients

def update_patient_status(patient_id, status):
    """Update patient status (e.g. to 'seen' or 'discharged')."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE patients SET status = ? WHERE id = ?", (status, patient_id))
    conn.commit()
    conn.close()
    
def authenticate(username):
    """Simple auth: returns user dict if username exists, else None."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    
    conn.close()
    if row:
        return dict(row)
    return None

def get_all_doctors():
    """Get list of doctors for assignment dropdown."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT username, full_name, department, experience_level FROM users WHERE role = 'doctor'")
    rows = c.fetchall()
    
    doctors = [dict(row) for row in rows]
    conn.close()
    return doctors

def register_patient(username, full_name, email, password):
    """Register a new patient account."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    try:
        # Simple password storage for demo - use proper hashing (bcrypt) in production
        c.execute(
            "INSERT INTO users (username, role, full_name, email, password_hash) VALUES (?, ?, ?, ?, ?)",
            (username, 'patient', full_name, email, password)
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False  # Username already exists

def authenticate_with_password(username, password):
    """Authenticate user with password."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM users WHERE username = ? AND password_hash = ?", (username, password))
    row = c.fetchone()
    
    conn.close()
    if row:
        return dict(row)
    return None

def get_doctor_by_risk_and_experience(risk_level, department):
    """Get best available doctor based on risk level and experience."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    # Map risk to minimum experience level
    min_experience = {'High': 4, 'Medium': 3, 'Low': 1}.get(risk_level, 3)
    
    # Get doctors in the department with sufficient experience, ordered by experience DESC
    c.execute(
        """SELECT username, full_name, department, experience_level 
           FROM users 
           WHERE role = 'doctor' 
           AND department = ? 
           AND experience_level >= ?
           ORDER BY experience_level DESC
           LIMIT 1""",
        (department, min_experience)
    )
    row = c.fetchone()
    
    # If no doctor found in department with required experience, get any doctor in department
    if not row:
        c.execute(
            """SELECT username, full_name, department, experience_level 
               FROM users 
               WHERE role = 'doctor' AND department = ?
               ORDER BY experience_level DESC
               LIMIT 1""",
            (department,)
        )
        row = c.fetchone()
    
    conn.close()
    return dict(row) if row else None

# Initialize on module load? Better to call explicitly in app.

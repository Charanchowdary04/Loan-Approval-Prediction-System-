"""
Loan Approval Prediction System
Flask + MySQL Workbench (Charan@2905) / SQLite + scikit-learn (ML prediction)
Run: python app.py  ->  http://127.0.0.1:5000
"""
import os
import sqlite3
from functools import wraps

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import pymysql
    HAS_PYMYSQL = True
except ImportError:
    HAS_PYMYSQL = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "users.db")
MODEL_PATH = os.path.join(BASE_DIR, "model", "loan_model_v2.pkl")

# MySQL Configuration
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "Charan@2905")
MYSQL_DB = os.getenv("MYSQL_DB", "loan_approval_db")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))

DEFAULT_BANK_OPTIONS = [
    "Canara Bank",
    "State Bank of India",
    "HDFC Bank",
    "ICICI Bank",
    "Axis Bank",
    "Kotak Mahindra Bank",
    "Bank of Baroda",
    "Punjab National Bank",
]

app = Flask(__name__)
app.secret_key = "canara-bank-loan-desk-2026"

try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    scaler = bundle["scaler"]
    encoders = bundle["encoders"]
    NUM_COLS = bundle["num_cols"]
    CAT_COLS = bundle["cat_cols"]
    MODEL_NAME = bundle["model_name"]
except FileNotFoundError:
    model = None
    scaler = None
    encoders = None
    NUM_COLS = []
    CAT_COLS = []
    MODEL_NAME = "Model not found"


# ---------- Database Connections ----------
def get_mysql_conn():
    if not HAS_PYMYSQL:
        return None
    try:
        conn = pymysql.connect(
            host=MYSQL_HOST,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=MYSQL_DB,
            port=MYSQL_PORT,
            autocommit=True,
            cursorclass=pymysql.cursors.DictCursor,
        )
        return conn
    except Exception as err:
        print(f"MySQL connection warning: {err}")
        return None


def init_db():
    # 1. Initialize MySQL Database & Workbench Tables
    if HAS_PYMYSQL:
        try:
            root_conn = pymysql.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                port=MYSQL_PORT,
                autocommit=True,
            )
            with root_conn.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_DB}")
            root_conn.close()

            mysql_conn = get_mysql_conn()
            if mysql_conn:
                with mysql_conn.cursor() as cur:
                    # Users table with email & phone support
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            username VARCHAR(100) UNIQUE NOT NULL,
                            email VARCHAR(100),
                            phone VARCHAR(50),
                            password_hash VARCHAR(255) NOT NULL,
                            security_answer VARCHAR(255) NOT NULL DEFAULT '',
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                        """
                    )

                    # Banks table
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS banks (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            bank_name VARCHAR(100) UNIQUE NOT NULL,
                            code VARCHAR(20) NOT NULL,
                            base_interest_rate DECIMAL(5,2) DEFAULT 7.50,
                            min_credit_score INT DEFAULT 620,
                            max_loan_amount DECIMAL(12,2) DEFAULT 500000.00,
                            status VARCHAR(20) DEFAULT 'ACTIVE'
                        )
                        """
                    )

                    # Seed Banks
                    default_banks = [
                        ('Canara Bank', 'CNR', 7.50, 620, 500000.00, 'ACTIVE'),
                        ('State Bank of India', 'SBI', 7.25, 650, 750000.00, 'ACTIVE'),
                        ('HDFC Bank', 'HDFC', 7.95, 680, 1000000.00, 'ACTIVE'),
                        ('ICICI Bank', 'ICICI', 8.10, 670, 850000.00, 'ACTIVE'),
                        ('Axis Bank', 'AXIS', 8.25, 660, 600000.00, 'ACTIVE'),
                        ('Kotak Mahindra Bank', 'KOTAK', 8.35, 690, 900000.00, 'ACTIVE'),
                        ('Bank of Baroda', 'BOB', 7.40, 630, 550000.00, 'ACTIVE'),
                        ('Punjab National Bank', 'PNB', 7.45, 625, 500000.00, 'ACTIVE'),
                    ]
                    for b in default_banks:
                        cur.execute(
                            """
                            INSERT INTO banks (bank_name, code, base_interest_rate, min_credit_score, max_loan_amount, status)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON DUPLICATE KEY UPDATE base_interest_rate=VALUES(base_interest_rate)
                            """,
                            b,
                        )

                    # Seed default admin user
                    cur.execute("SELECT id FROM users WHERE username=%s", ("training",))
                    if not cur.fetchone():
                        cur.execute(
                            "INSERT INTO users (username, email, phone, password_hash, security_answer) VALUES (%s, %s, %s, %s, %s)",
                            ("training", "training@canarabank.com", "9876543210", generate_password_hash("training123"), "canara"),
                        )

                    # Loan Applications table with applicant_name
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS loan_applications (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            username VARCHAR(100) NOT NULL,
                            applicant_name VARCHAR(100) DEFAULT 'Applicant',
                            bank_name VARCHAR(100) NOT NULL,
                            applicant_age INT,
                            occupation_status VARCHAR(50),
                            years_employed DECIMAL(4,1),
                            annual_income DECIMAL(12,2),
                            credit_score INT,
                            credit_history_years DECIMAL(4,1),
                            savings_assets DECIMAL(12,2),
                            current_debt DECIMAL(12,2),
                            defaults_on_file INT,
                            delinquencies_last_2yrs INT,
                            derogatory_marks INT,
                            product_type VARCHAR(50),
                            loan_intent VARCHAR(50),
                            loan_amount DECIMAL(12,2),
                            interest_rate DECIMAL(5,2),
                            debt_to_income_ratio DECIMAL(6,4),
                            loan_to_income_ratio DECIMAL(6,4),
                            payment_to_income_ratio DECIMAL(6,4),
                            prediction_result VARCHAR(20),
                            confidence_pct DECIMAL(5,2),
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                        """
                    )
                mysql_conn.close()
                print("MySQL Database loan_approval_db initialized successfully.")
        except Exception as e:
            print("MySQL Init Notice:", e)

    # 2. Initialize Fallback SQLite
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               username TEXT UNIQUE NOT NULL,
               password_hash TEXT NOT NULL,
               security_answer TEXT NOT NULL DEFAULT ''
           )"""
    )
    conn.commit()

    cur = conn.execute("PRAGMA table_info(users)")
    cols = [row[1] for row in cur.fetchall()]
    if "email" not in cols:
        try:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass
    if "phone" not in cols:
        try:
            conn.execute("ALTER TABLE users ADD COLUMN phone TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass

    conn.execute(
        "INSERT OR IGNORE INTO users (username, email, phone, password_hash, security_answer) VALUES (?, ?, ?, ?, ?)",
        ("training", "training@canarabank.com", "9876543210", generate_password_hash("training123"), "canara"),
    )
    conn.commit()
    conn.close()



def get_user(identifier):
    clean_id = identifier.strip().lower()
    # Try MySQL first by username OR email OR phone
    mysql_conn = get_mysql_conn()
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute(
                    "SELECT id, username, password_hash, security_answer FROM users WHERE LOWER(username)=%s OR LOWER(email)=%s OR phone=%s",
                    (clean_id, clean_id, clean_id),
                )
                row = cur.fetchone()
                if row:
                    mysql_conn.close()
                    return (row["id"], row["username"], row["password_hash"], row["security_answer"])
            mysql_conn.close()
        except Exception as e:
            print("MySQL query user error:", e)

    # Fallback to SQLite
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "SELECT id, username, password_hash, security_answer FROM users WHERE LOWER(username)=? OR LOWER(email)=? OR phone=?",
        (clean_id, clean_id, clean_id),
    )
    row = cur.fetchone()
    conn.close()
    return row


def create_user(username, password, security_answer, email="", phone=""):
    sec_ans = security_answer.strip().lower()
    pass_hash = generate_password_hash(password)
    user_name = username.strip().lower()

    # Write to MySQL
    mysql_conn = get_mysql_conn()
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO users (username, email, phone, password_hash, security_answer) VALUES (%s, %s, %s, %s, %s)",
                    (user_name, email.strip().lower(), phone.strip(), pass_hash, sec_ans),
                )
            mysql_conn.close()
        except Exception as e:
            print("MySQL create user error:", e)

    # Write to SQLite
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO users (username, email, phone, password_hash, security_answer) VALUES (?, ?, ?, ?, ?)",
        (user_name, email.strip().lower(), phone.strip(), pass_hash, sec_ans),
    )
    conn.commit()
    conn.close()


def update_password(username, new_password):
    pass_hash = generate_password_hash(new_password)
    clean_id = username.strip().lower()

    mysql_conn = get_mysql_conn()
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute("UPDATE users SET password_hash=%s WHERE LOWER(username)=%s OR LOWER(email)=%s OR phone=%s", (pass_hash, clean_id, clean_id, clean_id))
            mysql_conn.close()
        except Exception as e:
            print("MySQL update password error:", e)

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE users SET password_hash=? WHERE LOWER(username)=? OR LOWER(email)=? OR phone=?",
        (pass_hash, clean_id, clean_id, clean_id),
    )
    conn.commit()
    conn.close()


def get_connected_banks():
    mysql_conn = get_mysql_conn()
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute("SELECT bank_name, code, base_interest_rate, min_credit_score, status FROM banks WHERE status='ACTIVE'")
                rows = cur.fetchall()
                if rows:
                    mysql_conn.close()
                    return rows
            mysql_conn.close()
        except Exception as e:
            print("MySQL get_connected_banks error:", e)

    return [{"bank_name": b, "code": b[:3].upper(), "base_interest_rate": 7.50, "min_credit_score": 620, "status": "ACTIVE"} for b in DEFAULT_BANK_OPTIONS]


def record_loan_application(username, form_data, result, probability):
    mysql_conn = get_mysql_conn()
    applicant_name = form_data.get("applicant_name", "Applicant").strip() or "Applicant"
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO loan_applications (
                        username, applicant_name, bank_name, applicant_age, occupation_status, years_employed,
                        annual_income, credit_score, credit_history_years, savings_assets, current_debt,
                        defaults_on_file, delinquencies_last_2yrs, derogatory_marks, product_type,
                        loan_intent, loan_amount, interest_rate, debt_to_income_ratio,
                        loan_to_income_ratio, payment_to_income_ratio, prediction_result, confidence_pct
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    """,
                    (
                        username,
                        applicant_name,
                        form_data.get("bank_name", "Canara Bank"),
                        int(form_data.get("age", 0)),
                        form_data.get("occupation_status", "Employed"),
                        float(form_data.get("years_employed", 0)),
                        float(form_data.get("annual_income", 0)),
                        int(form_data.get("credit_score", 0)),
                        float(form_data.get("credit_history_years", 0)),
                        float(form_data.get("savings_assets", 0)),
                        float(form_data.get("current_debt", 0)),
                        int(form_data.get("defaults_on_file", 0)),
                        int(form_data.get("delinquencies_last_2yrs", 0)),
                        int(form_data.get("derogatory_marks", 0)),
                        form_data.get("product_type", "Personal Loan"),
                        form_data.get("loan_intent", "Personal"),
                        float(form_data.get("loan_amount", 0)),
                        float(form_data.get("interest_rate", 0)),
                        float(form_data.get("debt_to_income_ratio", 0)),
                        float(form_data.get("loan_to_income_ratio", 0)),
                        float(form_data.get("payment_to_income_ratio", 0)),
                        result,
                        probability,
                    ),
                )
            mysql_conn.close()
            print("Loan application saved!")
        except Exception as e:
            print("MySQL record error:", e)


def get_recent_applications(username, limit=10):
    mysql_conn = get_mysql_conn()
    if mysql_conn:
        try:
            with mysql_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT applicant_name, bank_name, loan_amount, credit_score, prediction_result, confidence_pct, created_at
                    FROM loan_applications
                    WHERE username=%s
                    ORDER BY id DESC LIMIT %s
                    """,
                    (username, limit),
                )
                rows = cur.fetchall()
                mysql_conn.close()
                return rows
        except Exception as e:
            print("MySQL get_recent_applications error:", e)
    return []


def get_dashboard_metrics():
    metrics = []
    success_rate = 0.0
    failure_rate = 0.0
    precision = 0.0
    recall = 0.0
    f1_score = 0.0

    metrics_path = os.path.join(BASE_DIR, "reports", "model_comparison_metrics.csv")
    if os.path.exists(metrics_path):
        try:
            metrics_df = pd.read_csv(metrics_path)
            metrics = metrics_df.to_dict(orient="records")
            top_row = metrics_df.sort_values("F1-Score", ascending=False).iloc[0]
            success_rate = round(float(top_row["Accuracy"]) * 100, 2)
            failure_rate = round(100 - success_rate, 2)
            precision = round(float(top_row["Precision"]) * 100, 2)
            recall = round(float(top_row["Recall"]) * 100, 2)
            f1_score = round(float(top_row["F1-Score"]) * 100, 2)
        except Exception:
            metrics = []

    return {
        "success_rate": success_rate,
        "failure_rate": failure_rate,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "metrics": metrics,
    }


# ---------- Auth guard ----------
def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return wrapper


# ---------- Routes ----------
@app.route("/")
def home():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("project_dashboard"))


@app.route("/project-dashboard")
def project_dashboard():
    metrics = []
    metrics_path = os.path.join(BASE_DIR, "reports", "model_comparison_metrics.csv")
    if os.path.exists(metrics_path):
        try:
            metrics_df = pd.read_csv(metrics_path)
            metrics = metrics_df.to_dict(orient="records")
        except Exception:
            metrics = []

    return render_template(
        "project_dashboard.html",
        username=session.get("username"),
        model_ready=os.path.exists(MODEL_PATH),
        metrics=metrics,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form.get("email", "").strip()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        security_answer = request.form.get("security_answer", "").strip()

        if not username or not password or not security_answer:
            flash("Username, password, and security answer are required.")
        elif password != confirm_password:
            flash("Passwords do not match.")
        elif len(password) < 4:
            flash("Password must be at least 4 characters long.")
        elif get_user(username) or (email and get_user(email)) or (phone and get_user(phone)):
            flash("An account with this username, email, or phone number already exists.")
        else:
            create_user(username, password, security_answer, email=email, phone=phone)
            flash("Account created successfully. Please log in.")
            return redirect(url_for("login"))
    return render_template("register.html")



@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form.get("password", "")
        user = get_user(username)
        if user and check_password_hash(user[2], password):
            session["username"] = username
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.")
    return render_template("login.html")


@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        username = request.form["username"].strip()
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")
        security_answer = request.form.get("security_answer", "").strip().lower()
        user = get_user(username)

        if not username or not new_password or not security_answer:
            flash("Please fill all required fields.")
        elif not user:
            flash("Username not found.")
        elif user[3].lower() != security_answer:
            flash("Security answer is incorrect.")
        elif new_password != confirm_password:
            flash("New passwords do not match.")
        else:
            update_password(username, new_password)
            flash("Password reset successful. Please sign in.")
            return redirect(url_for("login"))
    return render_template("forgot_password.html")


@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    result = None
    probability = None
    form_data = {}
    dashboard_metrics = get_dashboard_metrics()
    connected_banks = get_connected_banks()
    bank_options = [b["bank_name"] if isinstance(b, dict) else b for b in connected_banks]

    if request.method == "POST":
        form_data = request.form.to_dict()
        if model is None or scaler is None or encoders is None:
            flash("The loan model is not available yet. Please run the training pipeline first.")
        else:
            try:
                row = {
                    "age": float(form_data["age"]),
                    "years_employed": float(form_data["years_employed"]),
                    "annual_income": float(form_data["annual_income"]),
                    "credit_score": float(form_data["credit_score"]),
                    "credit_history_years": float(form_data["credit_history_years"]),
                    "savings_assets": float(form_data["savings_assets"]),
                    "current_debt": float(form_data["current_debt"]),
                    "defaults_on_file": float(form_data["defaults_on_file"]),
                    "delinquencies_last_2yrs": float(form_data["delinquencies_last_2yrs"]),
                    "derogatory_marks": float(form_data["derogatory_marks"]),
                    "loan_amount": float(form_data["loan_amount"]),
                    "interest_rate": float(form_data["interest_rate"]),
                    "debt_to_income_ratio": float(form_data["debt_to_income_ratio"]),
                    "loan_to_income_ratio": float(form_data["loan_to_income_ratio"]),
                    "payment_to_income_ratio": float(form_data["payment_to_income_ratio"]),
                    "occupation_status": form_data["occupation_status"],
                    "product_type": form_data["product_type"],
                    "loan_intent": form_data["loan_intent"],
                }
                X = pd.DataFrame([row])[NUM_COLS + CAT_COLS]
                for col in CAT_COLS:
                    X[col] = encoders[col].transform(X[col])
                X[NUM_COLS] = scaler.transform(X[NUM_COLS])

                pred = model.predict(X)[0]
                proba = model.predict_proba(X)[0][1]
                result = "APPROVED" if pred == 1 else "REJECTED"
                probability = round(proba * 100, 2)

                # Record application into MySQL Workbench DB
                record_loan_application(session["username"], form_data, result, probability)
            except Exception as e:
                flash(f"Error processing input: {e}")

    recent_apps = get_recent_applications(session["username"], limit=5)

    return render_template(
        "dashboard.html",
        username=session["username"],
        result=result,
        probability=probability,
        form_data=form_data,
        model_name=MODEL_NAME,
        bank_options=bank_options,
        connected_banks=connected_banks,
        recent_apps=recent_apps,
        dashboard_metrics=dashboard_metrics,
        mysql_connected=HAS_PYMYSQL and bool(get_mysql_conn()),
    )


if __name__ == "__main__":
    init_db()
    app.run(debug=True)

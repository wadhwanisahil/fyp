from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, Response
import sqlite3
import os
import cv2
import time
import hashlib
import secrets
import string
import base64
import pickle
from datetime import datetime, timedelta
from flask_mail import Mail, Message
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
import json
import numpy as np

from face_model import FaceRecognitionModel
from verification_state import FrameObservation, TemporalVerificationBuffer

# ------------------- App Configuration -------------------
app = Flask(__name__)
app.secret_key = "regface_secret_key"
DB_NAME = "database.db"
FACE_MODEL_TYPE = os.getenv("FACE_MODEL_TYPE", "FaceNet")
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.65"))
FACE_MATCH_MARGIN = float(os.getenv("FACE_MATCH_MARGIN", "0.10"))
FACE_STABILITY_WINDOW = int(os.getenv("FACE_STABILITY_WINDOW", "5"))
FACE_STABILITY_REQUIRED = int(os.getenv("FACE_STABILITY_REQUIRED", "4"))

_face_model = None
_face_model_error = None
_verification_buffers = {}

# Flask-Mail Configuration (Gmail)
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'regface4@gmail.com'  # Your Gmail
app.config['MAIL_PASSWORD'] = 'znjl fhdt fwvt eqsb'  # App-specific password
app.config['MAIL_DEFAULT_SENDER'] = 'regface4@gmail.com'

mail = Mail(app)

# Google OAuth Configuration
GOOGLE_CLIENT_ID = '523490240294-h4udfgeh4u34lfkic1gslmvhg6qjdj8g.apps.googleusercontent.com'  # Professional RegFace email Google Client ID

# ------------------- Database Setup -------------------
def init_db():
    """Creates necessary tables if not exist, including the new feedback table."""
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()

        # Table for candidate registration
        cur.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            lastname TEXT,
            nic TEXT,
            email TEXT,
            program TEXT,
            contact TEXT,
            image1 BLOB,
            image2 BLOB,
            image3 BLOB,
            image4 BLOB,
            face_embedding BLOB,
            embedding_model TEXT,
            embedding_created_at TIMESTAMP,
            last_verified_at TIMESTAMP
        )''')

        # Migration: add face-recognition columns to existing users table
        try:
            cur.execute("PRAGMA table_info(users)")
            user_columns = [column[1] for column in cur.fetchall()]

            if 'face_embedding' not in user_columns:
                cur.execute("ALTER TABLE users ADD COLUMN face_embedding BLOB")
                print("Added face_embedding column to users table")

            if 'embedding_model' not in user_columns:
                cur.execute("ALTER TABLE users ADD COLUMN embedding_model TEXT")
                print("Added embedding_model column to users table")

            if 'embedding_created_at' not in user_columns:
                cur.execute("ALTER TABLE users ADD COLUMN embedding_created_at TIMESTAMP")
                print("Added embedding_created_at column to users table")

            if 'last_verified_at' not in user_columns:
                cur.execute("ALTER TABLE users ADD COLUMN last_verified_at TIMESTAMP")
                print("Added last_verified_at column to users table")
        except Exception as e:
            print(f"Users migration info: {e}")

        # Table for login accounts
        cur.execute('''CREATE TABLE IF NOT EXISTS accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password TEXT,
            google_id TEXT,
            auth_method TEXT DEFAULT 'email'
        )''')
        
        # Migration: Add new columns to existing accounts table
        try:
            cur.execute("PRAGMA table_info(accounts)")
            columns = [column[1] for column in cur.fetchall()]
            
            if 'google_id' not in columns:
                cur.execute("ALTER TABLE accounts ADD COLUMN google_id TEXT")
                print("Added google_id column to accounts table")
            
            if 'auth_method' not in columns:
                cur.execute("ALTER TABLE accounts ADD COLUMN auth_method TEXT DEFAULT 'email'")
                print("Added auth_method column to accounts table")
        except Exception as e:
            print(f"Migration info: {e}")
        
        # 🆕 NEW: Table for feedback submission
        cur.execute('''CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            role TEXT NOT NULL,
            speed_rating INTEGER NOT NULL,
            clarity_rating INTEGER NOT NULL,
            suggestions TEXT NOT NULL,
            contact_email TEXT,
            submitted_on TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
        
        # Table for user profiles
        cur.execute('''CREATE TABLE IF NOT EXISTS user_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT UNIQUE NOT NULL,
            full_name TEXT,
            date_of_birth TEXT,
            gender TEXT,
            phone TEXT,
            address TEXT,
            city TEXT,
            country TEXT,
            bio TEXT,
            profile_picture BLOB,
            updated_on TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_email) REFERENCES accounts(email)
        )''')
        
        # 🆕 NEW: Table for password reset tokens
        cur.execute('''CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL,
            token TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            used BOOLEAN DEFAULT 0
        )''')
        
        # 🆕 NEW: Table for user activities
        cur.execute('''CREATE TABLE IF NOT EXISTS user_activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            activity_type TEXT NOT NULL,
            activity_description TEXT NOT NULL,
            activity_icon TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_email) REFERENCES accounts(email)
        )''')

        # Table for face authentication attempts
        cur.execute('''CREATE TABLE IF NOT EXISTS auth_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            detected_email TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT NOT NULL,
            confidence REAL,
            image BLOB,
            model_type TEXT,
            FOREIGN KEY (user_email) REFERENCES accounts(email),
            FOREIGN KEY (detected_email) REFERENCES accounts(email)
        )''')

        # Table for gate verification events (thesis schema)
        cur.execute('''CREATE TABLE IF NOT EXISTS verification_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT,
            admin_email TEXT,
            verification_status TEXT NOT NULL,
            similarity_score REAL,
            remarks TEXT,
            verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')

        conn.commit()

# ------------------- Helper Functions -------------------
def get_face_model():
    """Lazily initialize the face model once per process."""
    global _face_model, _face_model_error

    if _face_model is not None:
        return _face_model
    if _face_model_error is not None:
        return None

    try:
        _face_model = FaceRecognitionModel(model_type=FACE_MODEL_TYPE, device="cpu")
    except Exception as e:
        _face_model_error = str(e)
        print(f"Face model initialization failed: {_face_model_error}")
        _face_model = None

    return _face_model


def get_model_signature(model):
    """Return the model tag stored with embeddings for consistency checks."""
    if model is None:
        return None
    model_info = model.get_model_info()
    return model_info.get('model_tag') or model_info.get('model_type')


def get_temporal_buffer(buffer_key):
    """Return per-session temporal state for stable multi-frame verification."""
    buffer_state = _verification_buffers.get(buffer_key)
    if buffer_state is None:
        buffer_state = TemporalVerificationBuffer(
            window_size=FACE_STABILITY_WINDOW,
            required_votes=FACE_STABILITY_REQUIRED,
        )
        _verification_buffers[buffer_key] = buffer_state
    return buffer_state


def decode_base64_image(image_data):
    """Decode a base64 data URL to raw bytes."""
    if not image_data:
        return None

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        return base64.b64decode(image_data)
    except Exception:
        return None


def image_bytes_to_frame(image_bytes):
    """Convert raw bytes to an OpenCV image."""
    if not image_bytes:
        return None
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)


def embedding_to_blob(embedding):
    """Serialize embedding vector for SQLite storage."""
    if embedding is None:
        return None
    return pickle.dumps(np.asarray(embedding, dtype=np.float32))


def blob_to_embedding(blob_data):
    """Deserialize embedding vector from SQLite storage."""
    if not blob_data:
        return None

    try:
        embedding = pickle.loads(blob_data)
        return np.asarray(embedding, dtype=np.float32).flatten()
    except Exception:
        return None


def aggregate_embeddings(embeddings):
    """Average multiple embeddings and normalize to unit length."""
    if not embeddings:
        return None

    vectors = [np.asarray(e, dtype=np.float32).flatten() for e in embeddings if e is not None]
    if not vectors:
        return None

    reference_length = len(vectors[0])
    if reference_length <= 0:
        return None

    consistent_vectors = [vector for vector in vectors if len(vector) == reference_length]
    if not consistent_vectors:
        return None

    averaged = np.mean(np.stack(consistent_vectors), axis=0)
    norm = np.linalg.norm(averaged)
    if norm == 0:
        return None

    return (averaged / norm).astype(np.float32)


def generate_embedding_from_bytes(image_bytes, model):
    """Generate one validated deep embedding from image bytes."""
    if model is None:
        return {
            'embedding': None,
            'status': 'MODEL_UNAVAILABLE',
            'message': 'Face recognition engine is unavailable.',
        }

    frame = image_bytes_to_frame(image_bytes)
    if frame is None:
        return {
            'embedding': None,
            'status': 'INVALID_IMAGE',
            'message': 'Captured image could not be decoded.',
        }

    result = model.process_image(frame, require_single_face=True)
    embedding = None
    if result.embedding is not None:
        embedding = np.asarray(result.embedding, dtype=np.float32).flatten()

    return {
        'embedding': embedding,
        'status': result.status,
        'message': result.message,
    }


def build_enrollment_embedding(image_bytes_list, model, minimum_required=3):
    """Build one robust enrollment embedding from multiple validated captures."""
    embeddings = []
    image_results = []

    for index, image_bytes in enumerate(image_bytes_list, start=1):
        result = generate_embedding_from_bytes(image_bytes, model)
        if result['embedding'] is not None:
            embeddings.append(result['embedding'])
        image_results.append(
            {
                'image_index': index,
                'status': result['status'],
                'message': result['message'],
                'valid': result['embedding'] is not None,
            }
        )

    enrollment_embedding = None
    if len(embeddings) >= minimum_required:
        enrollment_embedding = aggregate_embeddings(embeddings)

    return {
        'embedding': enrollment_embedding,
        'valid_count': len(embeddings),
        'minimum_required': minimum_required,
        'results': image_results,
    }


def resolve_user_context():
    """Resolve display context for logged-in user sidebar."""
    user_name = session.get('user_name', 'User')
    profile_picture_url = None

    if 'user_email' not in session:
        return user_name, profile_picture_url

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?",
            (session['user_email'],),
        )
        profile_data = cur.fetchone()

        if profile_data:
            user_name = profile_data[0] if profile_data[0] else user_name
            profile_picture_url = url_for('get_profile_picture') if profile_data[1] is not None else None

    return user_name, profile_picture_url


def build_identity_label(user_row):
    """Build a display label for a matched user row."""
    if user_row is None:
        return None

    full_name = " ".join(
        part for part in [user_row['name'], user_row['lastname']] if part
    ).strip()
    if full_name:
        return full_name

    email = user_row['email'] if 'email' in user_row.keys() else None
    return email.split('@')[0] if email else 'Unknown'


def ensure_stored_user_embedding(cur, user_row, model):
    """Return a model-consistent embedding, rebuilding legacy rows when needed."""
    model_signature = get_model_signature(model)
    existing_embedding = blob_to_embedding(user_row['face_embedding'])
    existing_model = (user_row['embedding_model'] or '').strip() if 'embedding_model' in user_row.keys() else ''
    if existing_embedding is not None and existing_model == model_signature:
        return existing_embedding

    enrollment_result = build_enrollment_embedding(
        [user_row['image1'], user_row['image2'], user_row['image3'], user_row['image4']],
        model,
        minimum_required=3,
    )
    enrollment_embedding = enrollment_result['embedding']
    if enrollment_embedding is None:
        return None

    cur.execute(
        """UPDATE users
           SET face_embedding = ?, embedding_model = ?, embedding_created_at = ?
           WHERE id = ?""",
        (
            embedding_to_blob(enrollment_embedding),
            model_signature,
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            user_row['id'],
        ),
    )
    return enrollment_embedding


def log_auth_attempt(user_email, status, confidence, image_bytes=None, detected_email=None):
    """Persist face-authentication attempt in auth_logs."""
    model = get_face_model()
    model_name = get_model_signature(model) if model else 'Unavailable'

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO auth_logs
               (user_email, detected_email, status, confidence, image, model_type)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_email, detected_email, status, float(confidence), image_bytes, model_name),
        )
        conn.commit()


def log_user_activity(user_email, activity_type, activity_description, activity_icon='fa-circle-notch'):
    """Log user activity to database"""
    try:
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            # Use datetime.now() to get local time
            local_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cur.execute('''INSERT INTO user_activities 
                          (user_email, activity_type, activity_description, activity_icon, created_at) 
                          VALUES (?, ?, ?, ?, ?)''',
                       (user_email, activity_type, activity_description, activity_icon, local_time))
            conn.commit()
    except Exception as e:
        print(f"Error logging activity: {e}")

def get_time_ago(timestamp_str):
    """Convert timestamp to human-readable 'time ago' format"""
    try:
        timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
        now = datetime.now()
        diff = now - timestamp
        
        seconds = diff.total_seconds()
        
        if seconds < 60:
            return 'Just now'
        elif seconds < 3600:
            minutes = int(seconds / 60)
            return f'{minutes} minute{"s" if minutes != 1 else ""} ago'
        elif seconds < 86400:
            hours = int(seconds / 3600)
            return f'{hours} hour{"s" if hours != 1 else ""} ago'
        elif seconds < 604800:
            days = int(seconds / 86400)
            return f'{days} day{"s" if days != 1 else ""} ago'
        else:
            weeks = int(seconds / 604800)
            return f'{weeks} week{"s" if weeks != 1 else ""} ago'
    except Exception as e:
        print(f"Error parsing timestamp '{timestamp_str}': {e}")
        return 'Recently'

def generate_reset_code():
    """Generate a 6-digit reset code"""
    return ''.join(secrets.choice(string.digits) for _ in range(6))

def send_reset_email(email, reset_code):
    """Send password reset email with code"""
    try:
        msg = Message(
            subject='RegFace - Password Reset Code',
            recipients=[email],
            html=f'''
            <html>
                <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                    <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                        <h2 style="color: #2c3e50; text-align: center;">
                            <span style="color: #3498db;">RegFace</span> Password Reset
                        </h2>
                        <p style="color: #555; font-size: 16px;">Hello,</p>
                        <p style="color: #555; font-size: 16px;">
                            You requested to reset your password. Use the code below to reset your password:
                        </p>
                        <div style="text-align: center; margin: 30px 0;">
                            <div style="background-color: #3498db; color: white; font-size: 32px; font-weight: bold; padding: 20px; border-radius: 10px; letter-spacing: 5px;">
                                {reset_code}
                            </div>
                        </div>
                        <p style="color: #555; font-size: 14px;">
                            This code will expire in 15 minutes. If you didn't request this, please ignore this email.
                        </p>
                        <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                        <p style="color: #999; font-size: 12px; text-align: center;">
                            This is an automated message from RegFace. Please do not reply to this email.
                        </p>
                    </div>
                </body>
            </html>
            '''
        )
        mail.send(msg)
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False

@app.route('/')
def index():
    """Landing page with professional design"""
    return render_template('index.html')

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/features')
def features():
    """Features page"""
    return render_template('features.html')

@app.route('/HIW')
def hiw():
    """How It Works page"""
    return render_template('HIW.html')

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    """Contact page"""
    if request.method == 'POST':
        try:
            # Get form data
            name = request.form.get('name', '').strip()
            email = request.form.get('email', '').strip()
            subject = request.form.get('subject', '').strip()
            message = request.form.get('message', '').strip()
            
            # Validate required fields
            if not all([name, email, subject, message]):
                return jsonify({'success': False, 'message': 'All fields are required.'}), 400
            
            # Send email to support
            try:
                msg = Message(
                    subject=f'Contact Form: {subject}',
                    recipients=['regface4@gmail.com'],
                    html=f'''
                    <html>
                        <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                            <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                                <h2 style="color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px;">
                                    <span style="color: #3498db;">RegFace</span> Contact Form Submission
                                </h2>
                                <div style="margin: 20px 0;">
                                    <p style="color: #555; font-size: 16px; margin: 10px 0;">
                                        <strong style="color: #2c3e50;">From:</strong> {name}
                                    </p>
                                    <p style="color: #555; font-size: 16px; margin: 10px 0;">
                                        <strong style="color: #2c3e50;">Email:</strong> {email}
                                    </p>
                                    <p style="color: #555; font-size: 16px; margin: 10px 0;">
                                        <strong style="color: #2c3e50;">Subject:</strong> {subject}
                                    </p>
                                </div>
                                <div style="background-color: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; margin: 20px 0;">
                                    <p style="color: #2c3e50; font-size: 14px; margin: 0 0 10px 0;"><strong>Message:</strong></p>
                                    <p style="color: #555; font-size: 15px; line-height: 1.6; margin: 0;">{message}</p>
                                </div>
                                <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                                <p style="color: #999; font-size: 12px; text-align: center; margin: 0;">
                                    This message was sent from the RegFace contact form.<br>
                                    Reply directly to {email} to respond to the sender.
                                </p>
                            </div>
                        </body>
                    </html>
                    '''
                )
                mail.send(msg)
                
                return jsonify({
                    'success': True, 
                    'message': 'Thank you for contacting us! Your message has been sent successfully. We\'ll get back to you within 24 hours.'
                }), 200
                
            except Exception as e:
                print(f"Error sending contact email: {e}")
                return jsonify({
                    'success': False, 
                    'message': 'Sorry, there was an error sending your message. Please try again or contact us directly at regface4@gmail.com.'
                }), 500
                
        except Exception as e:
            print(f"Contact form error: {e}")
            return jsonify({
                'success': False, 
                'message': 'An error occurred. Please try again.'
            }), 500
    
    return render_template('contact.html')

@app.route('/help')
def help_support():
    """Help & Support page"""
    if 'user_email' not in session:
        flash('Please log in first.', 'error')
        return redirect(url_for('login'))
    
    user_name = session.get('user_name', 'User')
    profile_picture_url = None
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?", 
                   (session['user_email'],))
        profile_data = cur.fetchone()
        
        if profile_data:
            user_name = profile_data[0] if profile_data[0] else session['user_name']
            profile_picture_url = url_for('get_profile_picture') if profile_data[1] is not None else None
    
    return render_template('help_support.html', 
                          user_name=user_name,
                          profile_picture=profile_picture_url)

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page"""
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        # Simple authentication (in production, use hashed passwords)
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM accounts WHERE email = ? AND password = ?", (email, password))
            user = cur.fetchone()
            
        if user:
            session['user_email'] = email
            session['user_name'] = email.split('@')[0]
            log_user_activity(email, 'login', 'Successfully logged into account', 'fa-sign-in-alt')
            flash('Login successful!', 'success')
            return redirect(url_for('user_dashboard'))
        else:
            # Log failed login attempt
            log_user_activity(email, 'failed_login', f'Failed login attempt for {email}', 'fa-exclamation-triangle')
            flash('Invalid credentials. Please try again.', 'error')
    
    return render_template('login.html')

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    """Forgot password - send reset code"""
    if request.method == 'POST':
        email = request.form['email']
        
        # Check if email exists
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM accounts WHERE email = ?", (email,))
            user = cur.fetchone()
            
            if user:
                # Generate reset code
                reset_code = generate_reset_code()
                expires_at = datetime.now() + timedelta(minutes=15)
                
                # Store reset token
                cur.execute('''INSERT INTO password_reset_tokens (email, token, expires_at) 
                              VALUES (?, ?, ?)''', (email, reset_code, expires_at))
                conn.commit()
                
                # Send email
                if send_reset_email(email, reset_code):
                    flash('Password reset code has been sent to your email!', 'success')
                    return redirect(url_for('reset_password', email=email))
                else:
                    flash('Error sending email. Please try again later.', 'error')
            else:
                flash('Email not found. Please check and try again.', 'error')
    
    return render_template('forgot_password.html')

@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    """Reset password with code"""
    email = request.args.get('email', '')
    
    if request.method == 'POST':
        email = request.form['email']
        code = request.form['code']
        new_password = request.form['new_password']
        confirm_password = request.form['confirm_password']
        
        if new_password != confirm_password:
            flash('Passwords do not match!', 'error')
            return redirect(url_for('reset_password', email=email))
        
        # Verify code
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute('''SELECT * FROM password_reset_tokens 
                          WHERE email = ? AND token = ? AND used = 0 AND expires_at > ?''',
                       (email, code, datetime.now()))
            token = cur.fetchone()
            
            if token:
                # Update password
                cur.execute("UPDATE accounts SET password = ? WHERE email = ?", 
                           (new_password, email))
                
                # Mark token as used
                cur.execute("UPDATE password_reset_tokens SET used = 1 WHERE id = ?", 
                           (token[0],))
                conn.commit()
                
                flash('Password reset successful! Please login with your new password.', 'success')
                return redirect(url_for('login'))
            else:
                flash('Invalid or expired code. Please try again.', 'error')
    
    return render_template('reset_password.html', email=email)

@app.route('/google_login', methods=['POST'])
def google_login():
    """Handle Google OAuth login"""
    try:
        token = request.json.get('credential')
        
        # Verify the token
        idinfo = id_token.verify_oauth2_token(
            token, 
            google_requests.Request(), 
            GOOGLE_CLIENT_ID
        )
        
        # Get user info
        google_id = idinfo['sub']
        email = idinfo['email']
        name = idinfo.get('name', email.split('@')[0])
        
        # Check if user exists
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            
            # Get column names to handle both old and new schema
            cur.execute("PRAGMA table_info(accounts)")
            columns = [column[1] for column in cur.fetchall()]
            
            cur.execute("SELECT * FROM accounts WHERE email = ?", (email,))
            user = cur.fetchone()
            
            if not user:
                # Create new account with Google auth (no password required for Google login)
                is_new_account = True
                if 'google_id' in columns and 'auth_method' in columns:
                    cur.execute('''INSERT INTO accounts (email, phone, password, google_id, auth_method) 
                                  VALUES (?, ?, ?, ?, ?)''', (email, None, None, google_id, 'google'))
                else:
                    # Fallback for old schema - just create with email
                    cur.execute('''INSERT INTO accounts (email, phone, password) 
                                  VALUES (?, ?, ?)''', (email, None, 'google_auth_' + google_id[:10]))
                conn.commit()
                
                # Send welcome email for new Google account
                try:
                    msg = Message(
                        subject='Welcome to RegFace!',
                        recipients=[email],
                        html=f'''
                        <html>
                            <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                                <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                                    <h2 style="color: #2c3e50; text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 15px;">
                                        Welcome to <span style="color: #3498db;">RegFace</span>!
                                    </h2>
                                    <p style="color: #555; font-size: 16px; margin-top: 20px;">Hi {name},</p>
                                    <p style="color: #555; font-size: 16px;">
                                        Your account has been successfully created using Google Sign-In. Welcome aboard!
                                    </p>
                                    <div style="background-color: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; margin: 20px 0;">
                                        <h3 style="color: #3498db; margin-top: 0;">✓ Account Created</h3>
                                        <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Email:</strong> {email}</p>
                                        <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Sign-in Method:</strong> Google OAuth</p>
                                    </div>
                                    <p style="color: #555; font-size: 16px;">
                                        You can now access all RegFace services. To complete your experience, please enroll your facial recognition data.
                                    </p>
                                    <div style="text-align: center; margin: 30px 0;">
                                        <a href="http://localhost:5000/user_dashboard" style="display: inline-block; background-color: #3498db; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; font-weight: bold;">
                                            Go to Dashboard
                                        </a>
                                    </div>
                                    <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                                    <p style="color: #999; font-size: 12px; text-align: center;">
                                        Thank you for choosing RegFace!<br>
                                        This is an automated message. Please do not reply.<br>
                                        Need help? Contact us at <a href="mailto:regface4@gmail.com" style="color: #3498db;">regface4@gmail.com</a>
                                    </p>
                                </div>
                            </body>
                        </html>
                        '''
                    )
                    mail.send(msg)
                    print(f"Welcome email sent to {email} (Google Sign-in)")
                except Exception as email_error:
                    print(f"Error sending welcome email: {email_error}")
            else:
                # Update google_id if columns exist and not set
                if 'google_id' in columns and 'auth_method' in columns:
                    cur.execute("UPDATE accounts SET google_id = ?, auth_method = ? WHERE email = ?",
                               (google_id, 'google', email))
                    conn.commit()
        
        # Set session
        session['user_email'] = email
        session['user_name'] = name
        session['auth_method'] = 'google'
        log_user_activity(email, 'login', 'Logged in using Google OAuth', 'fa-sign-in-alt')
        
        return jsonify({'success': True, 'redirect': url_for('user_dashboard')})
        
    except Exception as e:
        import traceback
        print(f"Google login error: {e}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    """Admin login page"""
    if request.method == 'POST':
        email = request.form['email']  # Changed from 'username' to 'email'
        password = request.form['password']
        
        # Simple admin authentication (in production, use secure authentication)
        if email == 'admin@regface.com' and password == 'admin123':
            session['admin_logged_in'] = True
            session['admin_email'] = email
            log_user_activity(email, 'admin_login', 'Admin logged in successfully', 'fa-user-shield')
            flash('Admin login successful!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            # Log failed admin login attempt
            log_user_activity(email, 'failed_admin_login', f'Failed admin login attempt for {email}', 'fa-ban')
            flash('Invalid admin credentials.', 'error')
    
    return render_template('admin_login.html')


@app.route('/register_account', methods=['GET', 'POST'])
def register_account():
    """User account registration (for login credentials)"""
    # Clear any lingering flash messages when accessing registration page via GET
    if request.method == 'GET':
        session.pop('_flashes', None)
    
    if request.method == 'POST':
        email = request.form['email']
        phone = request.form['phone']
        password = request.form['password']
        confirm_password = request.form['confirm']
        
        # Check if passwords match
        if password != confirm_password:
            flash('Passwords do not match. Please try again.', 'error')
            return render_template('register_account.html')
        
        # Check if email already exists
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM accounts WHERE email = ?", (email,))
            existing_user = cur.fetchone()
            
            if existing_user:
                flash('Email already registered. Please use a different email or login.', 'error')
                return render_template('register_account.html')
            
            # Insert new account
            cur.execute("INSERT INTO accounts (email, phone, password) VALUES (?, ?, ?)",
                       (email, phone, password))
            conn.commit()
            
            # Log account creation
            log_user_activity(email, 'account_created', 'Account created successfully', 'fa-user-plus')
        
        # Send welcome email for new manual registration
        try:
            msg = Message(
                subject='Welcome to RegFace!',
                recipients=[email],
                html=f'''
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                        <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                            <h2 style="color: #2c3e50; text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 15px;">
                                Welcome to <span style="color: #3498db;">RegFace</span>!
                            </h2>
                            <p style="color: #555; font-size: 16px; margin-top: 20px;">Hello,</p>
                            <p style="color: #555; font-size: 16px;">
                                Your account has been successfully created! Welcome to RegFace - your advanced facial recognition platform.
                            </p>
                            <div style="background-color: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #27ae60; margin: 20px 0;">
                                <h3 style="color: #27ae60; margin-top: 0;">✓ Account Created Successfully</h3>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Email:</strong> {email}</p>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Phone:</strong> {phone}</p>
                            </div>
                            <p style="color: #555; font-size: 16px;">
                                You can now log in and start using RegFace services. Don't forget to complete your facial recognition enrollment to access all features!
                            </p>
                            <div style="text-align: center; margin: 30px 0;">
                                <a href="http://localhost:5000/login" style="display: inline-block; background-color: #3498db; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; font-weight: bold;">
                                    Login Now
                                </a>
                            </div>
                            <div style="background-color: #fff3cd; padding: 15px; border-radius: 5px; border-left: 4px solid #f39c12; margin: 20px 0;">
                                <p style="color: #856404; font-size: 14px; margin: 0;">
                                    <strong>🔒 Security Tip:</strong> Keep your login credentials secure and never share them with anyone.
                                </p>
                            </div>
                            <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                            <p style="color: #999; font-size: 12px; text-align: center;">
                                Thank you for choosing RegFace!<br>
                                This is an automated message. Please do not reply.<br>
                                Need help? Contact us at <a href="mailto:regface4@gmail.com" style="color: #3498db;">regface4@gmail.com</a>
                            </p>
                        </div>
                    </body>
                </html>
                '''
            )
            mail.send(msg)
            print(f"Welcome email sent to {email}")
        except Exception as email_error:
            print(f"Error sending welcome email: {email_error}")
        
        flash('Account created successfully! Please check your email and login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register_account.html')

def calculate_profile_completion(user_email):
    """Calculate profile completion percentage based on filled fields"""
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("""SELECT full_name, date_of_birth, gender, phone, address, 
                       city, country, bio, profile_picture FROM user_profiles 
                       WHERE user_email = ?""", (user_email,))
        profile = cur.fetchone()
        
        if not profile:
            return "0%"
        
        # Define fields and their weights
        fields = {
            'full_name': profile[0],
            'date_of_birth': profile[1],
            'gender': profile[2],
            'phone': profile[3],
            'address': profile[4],
            'city': profile[5],
            'country': profile[6],
            'bio': profile[7],
            'profile_picture': profile[8]
        }
        
        # Count filled fields
        filled_fields = sum(1 for value in fields.values() if value)
        total_fields = len(fields)
        
        # Calculate percentage
        completion = int((filled_fields / total_fields) * 100)
        return f"{completion}%"

@app.route('/user_dashboard')
def user_dashboard():
    """User dashboard after login"""
    if 'user_email' not in session:
        flash('Please log in first.', 'error')
        return redirect(url_for('login'))
    
    # Get user stats for dashboard
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get registration count for this user
        cur.execute("SELECT COUNT(*) FROM users WHERE email = ?", (session['user_email'],))
        registration_count = cur.fetchone()[0]

        # Get successful face verifications for this candidate
        cur.execute(
            """SELECT COUNT(*) FROM auth_logs
               WHERE detected_email = ? AND status = 'AUTH_SUCCESS'""",
            (session['user_email'],)
        )
        verification_count = cur.fetchone()[0]
        
        # Calculate profile completion dynamically
        profile_completion = calculate_profile_completion(session['user_email'])
        
        # Get user profile data for sidebar
        cur.execute("SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?", 
                   (session['user_email'],))
        profile_data = cur.fetchone()
        
        user_name = profile_data[0] if profile_data and profile_data[0] else session['user_name']
        has_profile_picture = profile_data and profile_data[1] is not None
        
        # Get recent user activities (last 4)
        cur.execute("""SELECT activity_type, activity_description, activity_icon, 
                      created_at
                      FROM user_activities 
                      WHERE user_email = ? 
                      ORDER BY created_at DESC 
                      LIMIT 4""", (session['user_email'],))
        activities = cur.fetchall()
        
        # Format activities with time ago
        formatted_activities = []
        for activity in activities:
            # Debug: print the raw timestamp
            print(f"DEBUG - Raw timestamp from DB: '{activity[3]}' (type: {type(activity[3])})")
            time_ago = get_time_ago(activity[3]) if activity[3] else 'Just now'
            print(f"DEBUG - Converted to: '{time_ago}'")
            formatted_activities.append({
                'type': activity[0],
                'description': activity[1],
                'icon': activity[2],
                'time': time_ago
            })
    
    return render_template('user_dashboard.html', 
                          user_name=user_name,
                          user_email=session['user_email'],
                          registration_count=registration_count,
                          verification_count=verification_count,
                          profile_completion=profile_completion,
                          profile_picture=url_for('get_profile_picture') if has_profile_picture else None,
                          recent_activities=formatted_activities)

@app.route('/admin_dashboard')
def admin_dashboard():
    """Admin dashboard after login - Dynamic data"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get total accounts (registered users)
        cur.execute("SELECT COUNT(*) FROM accounts")
        total_accounts = cur.fetchone()[0]
        
        # Get total face enrollments
        cur.execute("SELECT COUNT(*) FROM users")
        total_enrollments = cur.fetchone()[0]
        
        # Get total feedback submissions
        cur.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cur.fetchone()[0]
        
        # Get failed login attempts (today)
        cur.execute("""
            SELECT COUNT(*) FROM user_activities 
            WHERE activity_type LIKE '%failed%login%'
            AND DATE(created_at) = DATE('now')
        """)
        failed_logins_today = cur.fetchone()[0]
        
        # Get recent user activities (last 5)
        cur.execute("""
            SELECT user_email, activity_type, activity_description, 
                   activity_icon, created_at
            FROM user_activities 
            ORDER BY created_at DESC 
            LIMIT 5
        """)
        recent_activities = cur.fetchall()
        
        # Format activities with time ago
        formatted_activities = []
        for activity in recent_activities:
            time_ago = get_time_ago(activity[4]) if activity[4] else 'Recently'
            formatted_activities.append({
                'email': activity[0],
                'type': activity[1],
                'description': activity[2],
                'icon': activity[3],
                'time': time_ago
            })
        
        # Get registration trend (last 7 days) from user_activities
        cur.execute("""
            SELECT DATE(created_at) as date, COUNT(DISTINCT user_email) as count
            FROM user_activities
            WHERE activity_type IN ('account_created', 'login')
            AND created_at >= datetime('now', '-7 days')
            GROUP BY DATE(created_at)
            ORDER BY date
        """)
        registration_trend = cur.fetchall()
        
        # Get recent accounts with profiles (last 10 for display)
        cur.execute("""
            SELECT a.id, a.email, a.phone, a.auth_method,
                   up.full_name
            FROM accounts a
            LEFT JOIN user_profiles up ON a.email = up.user_email
            ORDER BY a.id DESC
            LIMIT 10
        """)
        recent_accounts = cur.fetchall()
        
        # Get feedback rating averages
        cur.execute("""
            SELECT 
                AVG(speed_rating) as avg_speed,
                AVG(clarity_rating) as avg_clarity
            FROM feedback
        """)
        ratings = cur.fetchone()
        avg_speed = round(ratings[0], 1) if ratings[0] else 0
        avg_clarity = round(ratings[1], 1) if ratings[1] else 0
    
    return render_template('admin_dashboard.html',
                          total_accounts=total_accounts,
                          total_enrollments=total_enrollments,
                          total_feedback=total_feedback,
                          failed_logins_today=failed_logins_today,
                          recent_activities=formatted_activities,
                          registration_trend=registration_trend,
                          recent_accounts=recent_accounts,
                          avg_speed=avg_speed,
                          avg_clarity=avg_clarity)


@app.route('/admin_users')
def admin_users():
    """Admin user management page"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get all accounts with phone from either accounts or user_profiles table
        cur.execute("""
            SELECT a.id, a.email, 
                   COALESCE(a.phone, up.phone) as phone
            FROM accounts a
            LEFT JOIN user_profiles up ON a.email = up.user_email
            ORDER BY a.id DESC
        """)
        accounts = cur.fetchall()
        
        # Get total counts
        cur.execute("SELECT COUNT(*) FROM accounts")
        total_accounts = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM users")
        total_registrations = cur.fetchone()[0]
        
        # Count profiles with complete data
        cur.execute("""SELECT COUNT(*) FROM user_profiles 
                      WHERE full_name IS NOT NULL AND phone IS NOT NULL 
                      AND address IS NOT NULL AND profile_picture IS NOT NULL""")
        profiles_complete = cur.fetchone()[0]
    
    return render_template('admin_users.html',
                          accounts=accounts,
                          total_accounts=total_accounts,
                          total_registrations=total_registrations,
                          profiles_complete=profiles_complete)

@app.route('/admin_export_users')
def admin_export_users():
    """Export users data to CSV"""
    if not session.get('admin_logged_in'):
        return jsonify({'error': 'Unauthorized'}), 401
    
    import csv
    import io
    from flask import make_response
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get all user data with joined information
        cur.execute("""
            SELECT 
                a.id,
                a.email,
                COALESCE(a.phone, up.phone) as phone,
                a.auth_method,
                up.full_name,
                up.date_of_birth,
                up.gender,
                up.address,
                up.city,
                up.country,
                u.name as registration_name,
                u.lastname,
                u.nic,
                u.program,
                CASE WHEN u.id IS NOT NULL THEN 'Yes' ELSE 'No' END as face_enrolled
            FROM accounts a
            LEFT JOIN user_profiles up ON a.email = up.user_email
            LEFT JOIN users u ON a.email = u.email
            ORDER BY a.id DESC
        """)
        users_data = cur.fetchall()
    
    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow([
        'Account ID', 'Email', 'Phone', 'Auth Method', 'Full Name', 
        'Date of Birth', 'Gender', 'Address', 'City', 'Country',
        'Registration Name', 'Last Name', 'NIC', 'Program', 'Face Enrolled'
    ])
    
    # Write data rows
    for row in users_data:
        writer.writerow([
            row[0],  # Account ID
            row[1],  # Email
            row[2] if row[2] else 'N/A',  # Phone
            row[3] if row[3] else 'email',  # Auth Method
            row[4] if row[4] else 'N/A',  # Full Name
            row[5] if row[5] else 'N/A',  # Date of Birth
            row[6] if row[6] else 'N/A',  # Gender
            row[7] if row[7] else 'N/A',  # Address
            row[8] if row[8] else 'N/A',  # City
            row[9] if row[9] else 'N/A',  # Country
            row[10] if row[10] else 'N/A',  # Registration Name
            row[11] if row[11] else 'N/A',  # Last Name
            row[12] if row[12] else 'N/A',  # NIC
            row[13] if row[13] else 'N/A',  # Program
            row[14]  # Face Enrolled
        ])
    
    # Create response
    output.seek(0)
    response = make_response(output.getvalue())
    response.headers['Content-Type'] = 'text/csv'
    response.headers['Content-Disposition'] = f'attachment; filename=regface_users_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    
    return response

@app.route('/admin_user_profile/<int:account_id>')
def admin_user_profile(account_id):
    """Admin view of individual user profile"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get account info
        cur.execute("SELECT id, email, phone FROM accounts WHERE id = ?", (account_id,))
        account = cur.fetchone()
        
        if not account:
            flash('User not found.', 'error')
            return redirect(url_for('admin_users'))
        
        user_email = account[1]
        
        # Get profile data
        cur.execute("""SELECT id, user_email, full_name, date_of_birth, gender, 
                      phone, address, city, country, bio, profile_picture 
                      FROM user_profiles WHERE user_email = ?""", (user_email,))
        profile_data = cur.fetchone()
        
        # Get registration data
        cur.execute("""SELECT id, name, lastname, nic, email, program, contact,
                      image1, image2, image3, image4 FROM users WHERE email = ?""", (user_email,))
        registration_data = cur.fetchone()
        
        # Get registration count
        cur.execute("SELECT COUNT(*) FROM users WHERE email = ?", (user_email,))
        registration_count = cur.fetchone()[0]
        
        # Calculate profile completion
        profile_completion = calculate_profile_completion(user_email)
        
        # Convert profile picture to base64 if exists
        profile_picture = None
        if profile_data and profile_data[10]:
            import base64
            profile_picture = base64.b64encode(profile_data[10]).decode('utf-8')
        
        # Convert face images to base64 if exist
        if registration_data:
            registration_data = list(registration_data)
            for i in range(7, 11):  # image1 to image4
                if registration_data[i]:
                    import base64
                    registration_data[i] = base64.b64encode(registration_data[i]).decode('utf-8')
        
        full_name = profile_data[2] if profile_data and profile_data[2] else user_email.split('@')[0]
        phone = account[2] if account[2] else (profile_data[5] if profile_data else None)
    
    return render_template('admin_user_profile.html',
                          account_id=account[0],
                          user_email=user_email,
                          full_name=full_name,
                          phone=phone,
                          profile_data=profile_data,
                          profile_picture=profile_picture,
                          registration_data=registration_data,
                          registration_count=registration_count,
                          profile_completion=profile_completion)

@app.route('/admin_cancel_registration', methods=['POST'])
def admin_cancel_registration():
    """Admin route to cancel user registration and send notification email"""
    if not session.get('admin_logged_in'):
        return jsonify({'success': False, 'message': 'Unauthorized access'}), 401
    
    try:
        data = request.get_json()
        user_email = data.get('user_email')
        reason = data.get('reason', '').strip()
        
        if not user_email:
            return jsonify({'success': False, 'message': 'User email is required'}), 400
        
        if not reason:
            return jsonify({'success': False, 'message': 'Cancellation reason is required'}), 400
        
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            
            # Check if user has registration
            cur.execute("SELECT name, lastname FROM users WHERE email = ?", (user_email,))
            user_data = cur.fetchone()
            
            if not user_data:
                return jsonify({'success': False, 'message': 'No registration found for this user'}), 404
            
            user_name = f"{user_data[0]} {user_data[1]}"
            
            # Delete user registration
            cur.execute("DELETE FROM users WHERE email = ?", (user_email,))
            conn.commit()
        
        # Send cancellation email
        try:
            msg = Message(
                subject='RegFace - Registration Cancellation Notice',
                recipients=[user_email],
                html=f'''
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                        <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                            <h2 style="color: #2c3e50; text-align: center; border-bottom: 3px solid #e74c3c; padding-bottom: 15px;">
                                <span style="color: #3498db;">RegFace</span> - Registration Cancelled
                            </h2>
                            <p style="color: #555; font-size: 16px; margin-top: 20px;">Dear {user_name},</p>
                            <p style="color: #555; font-size: 16px;">
                                We regret to inform you that your face recognition registration has been cancelled by the administrator.
                            </p>
                            <div style="background-color: #fff3cd; padding: 20px; border-radius: 8px; border-left: 4px solid #f39c12; margin: 20px 0;">
                                <h3 style="color: #856404; margin-top: 0;">Reason for Cancellation:</h3>
                                <p style="color: #856404; font-size: 15px; line-height: 1.6; margin: 0;">{reason}</p>
                            </div>
                            <p style="color: #555; font-size: 16px;">
                                If you believe this was done in error or would like to re-register, please contact our support team or submit a new registration through your dashboard.
                            </p>
                            <div style="text-align: center; margin: 30px 0;">
                                <a href="http://localhost:5000/register" style="display: inline-block; background-color: #3498db; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; font-weight: bold;">
                                    Re-Register Now
                                </a>
                            </div>
                            <p style="color: #555; font-size: 14px;">
                                If you have any questions or concerns, please don't hesitate to contact us at 
                                <a href="mailto:regface4@gmail.com" style="color: #3498db;">regface4@gmail.com</a>
                            </p>
                            <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                            <p style="color: #999; font-size: 12px; text-align: center;">
                                This is an automated message from RegFace. Please do not reply to this email.
                            </p>
                        </div>
                    </body>
                </html>
                '''
            )
            mail.send(msg)
            print(f"Cancellation email sent to {user_email}")
        except Exception as email_error:
            print(f"Error sending cancellation email: {email_error}")
            # Continue even if email fails
        
        # Log the action
        log_user_activity(session.get('admin_email', 'admin'), 'registration_cancelled', 
                         f'Cancelled registration for {user_email}', 'fa-times-circle')
        
        return jsonify({
            'success': True, 
            'message': 'Registration cancelled successfully and notification email sent to user'
        }), 200
        
    except Exception as e:
        print(f"Error cancelling registration: {e}")
        return jsonify({
            'success': False, 
            'message': 'An error occurred while cancelling registration'
        }), 500

@app.route('/admin_send_message', methods=['POST'])
def admin_send_message():
    """Admin route to send custom message to user via email"""
    if not session.get('admin_logged_in'):
        return jsonify({'success': False, 'message': 'Unauthorized access'}), 401
    
    try:
        data = request.get_json()
        user_email = data.get('user_email')
        subject = data.get('subject', '').strip()
        message = data.get('message', '').strip()
        
        if not user_email:
            return jsonify({'success': False, 'message': 'User email is required'}), 400
        
        if not subject:
            return jsonify({'success': False, 'message': 'Message subject is required'}), 400
        
        if not message:
            return jsonify({'success': False, 'message': 'Message content is required'}), 400
        
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            
            # Get user name
            cur.execute("SELECT full_name FROM user_profiles WHERE user_email = ?", (user_email,))
            profile = cur.fetchone()
            user_name = profile[0] if profile and profile[0] else user_email.split('@')[0]
        
        # Send message email
        try:
            msg = Message(
                subject=f'RegFace Admin - {subject}',
                recipients=[user_email],
                html=f'''
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                        <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                            <h2 style="color: #2c3e50; text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 15px;">
                                <span style="color: #3498db;">RegFace</span> Administrator Message
                            </h2>
                            <p style="color: #555; font-size: 16px; margin-top: 20px;">Dear {user_name},</p>
                            <p style="color: #555; font-size: 16px;">
                                You have received a message from the RegFace administrator:
                            </p>
                            <div style="background-color: #e8f4f8; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; margin: 20px 0;">
                                <h3 style="color: #2c3e50; margin-top: 0;">{subject}</h3>
                                <p style="color: #555; font-size: 15px; line-height: 1.6; white-space: pre-wrap; margin: 0;">{message}</p>
                            </div>
                            <p style="color: #555; font-size: 14px;">
                                If you need to respond or have questions, please contact us at 
                                <a href="mailto:regface4@gmail.com" style="color: #3498db;">regface4@gmail.com</a>
                            </p>
                            <div style="text-align: center; margin: 30px 0;">
                                <a href="http://localhost:5000/user_dashboard" style="display: inline-block; background-color: #3498db; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; font-weight: bold;">
                                    Go to Dashboard
                                </a>
                            </div>
                            <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                            <p style="color: #999; font-size: 12px; text-align: center;">
                                This message was sent by the RegFace administrator.<br>
                                For support inquiries, contact us at regface4@gmail.com
                            </p>
                        </div>
                    </body>
                </html>
                '''
            )
            mail.send(msg)
            print(f"Admin message sent to {user_email}")
        except Exception as email_error:
            print(f"Error sending admin message: {email_error}")
            return jsonify({
                'success': False, 
                'message': 'Failed to send email. Please try again.'
            }), 500
        
        # Log the action
        log_user_activity(session.get('admin_email', 'admin'), 'message_sent', 
                         f'Sent message to {user_email}: {subject}', 'fa-envelope')
        
        return jsonify({
            'success': True, 
            'message': 'Message sent successfully to user'
        }), 200
        
    except Exception as e:
        print(f"Error sending message: {e}")
        return jsonify({
            'success': False, 
            'message': 'An error occurred while sending message'
        }), 500

@app.route('/admin_analytics')
def admin_analytics():
    """Admin analytics page"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get stats
        cur.execute("SELECT COUNT(*) FROM accounts")
        total_users = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM users")
        total_registrations = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cur.fetchone()[0]
        
        # Calculate average ratings
        cur.execute("SELECT AVG(speed_rating), AVG(clarity_rating) FROM feedback")
        ratings = cur.fetchone()
        avg_speed = round(ratings[0], 1) if ratings[0] else 0
        avg_clarity = round(ratings[1], 1) if ratings[1] else 0
        avg_rating = round((avg_speed + avg_clarity) / 2, 1) if ratings[0] else 0
        
        # Get registration trend (last 7 days) - DYNAMIC DATA
        from datetime import datetime, timedelta
        registration_dates = []
        registration_counts = []
        
        for i in range(6, -1, -1):  # Last 7 days
            date = datetime.now() - timedelta(days=i)
            day_name = date.strftime('%a')  # Mon, Tue, Wed, etc.
            date_str = date.strftime('%Y-%m-%d')
            
            # Count registrations for this day
            cur.execute("""
                SELECT COUNT(*) FROM accounts 
                WHERE date(id) = date(?)
            """, (date_str,))
            count = cur.fetchone()[0]
            
            registration_dates.append(day_name)
            registration_counts.append(count)
        
        # If no data, use minimal sample data for visualization
        if sum(registration_counts) == 0:
            registration_counts = [0, 0, 0, total_users, 0, 0, 0]
        
        # Get rating distributions
        cur.execute("SELECT speed_rating, COUNT(*) FROM feedback GROUP BY speed_rating")
        speed_data = dict(cur.fetchall())
        speed_distribution = [speed_data.get(i, 0) for i in range(1, 6)]
        
        cur.execute("SELECT clarity_rating, COUNT(*) FROM feedback GROUP BY clarity_rating")
        clarity_data = dict(cur.fetchall())
        clarity_distribution = [clarity_data.get(i, 0) for i in range(1, 6)]
    
    return render_template('admin_analytics.html',
                          total_users=total_users,
                          total_registrations=total_registrations,
                          total_feedback=total_feedback,
                          avg_rating=avg_rating,
                          registration_dates=registration_dates,
                          registration_counts=registration_counts,
                          speed_distribution=speed_distribution,
                          clarity_distribution=clarity_distribution)


@app.route('/admin_security')
def admin_security():
    """Admin security and audit page - Dynamic data"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Count successful logins from user_activities
        cur.execute("""
            SELECT COUNT(*) FROM user_activities 
            WHERE (activity_type = 'login' OR activity_type = 'admin_login')
            AND activity_description LIKE '%Successfully%'
        """)
        successful_logins = cur.fetchone()[0]
        
        # Count failed login attempts from user_activities
        cur.execute("""
            SELECT COUNT(*) FROM user_activities 
            WHERE activity_type LIKE '%failed%login%'
        """)
        failed_attempts = cur.fetchone()[0]
        
        # Count suspicious activities (multiple failed attempts from same email in last 24 hours)
        cur.execute("""
            SELECT COUNT(DISTINCT user_email) FROM user_activities 
            WHERE activity_type LIKE '%failed%login%'
            AND datetime(created_at) >= datetime('now', '-1 day')
            GROUP BY user_email
            HAVING COUNT(*) >= 3
        """)
        suspicious_result = cur.fetchall()
        suspicious_activities = len(suspicious_result)
        
        # Count total accounts (active sessions approximation)
        cur.execute("SELECT COUNT(*) FROM accounts")
        active_sessions = cur.fetchone()[0]
        
        # Get recent security events from user_activities (last 15)
        cur.execute("""
            SELECT user_email, activity_type, activity_description, 
                   activity_icon, created_at
            FROM user_activities 
            ORDER BY created_at DESC 
            LIMIT 15
        """)
        recent_activities = cur.fetchall()
        
        # Format activities with time ago
        formatted_activities = []
        for activity in recent_activities:
            time_ago = get_time_ago(activity[4]) if activity[4] else 'Recently'
            formatted_activities.append({
                'email': activity[0],
                'type': activity[1],
                'description': activity[2],
                'icon': activity[3],
                'time': time_ago
            })
    
    return render_template('admin_security.html',
                          successful_logins=successful_logins,
                          failed_attempts=failed_attempts,
                          suspicious_activities=suspicious_activities,
                          active_sessions=active_sessions,
                          recent_activities=formatted_activities)

@app.route('/admin_logout')
def admin_logout():
    """Admin logout"""
    session.pop('admin_logged_in', None)
    session.pop('admin_email', None)
    flash('Admin logged out successfully.', 'info')
    return redirect(url_for('index'))

@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/register', methods=['GET'])
def register():
    """Candidate registration page for face enrollment"""
    if 'user_email' not in session:
        flash('Please log in first.', 'error')
        return redirect(url_for('login'))
    
    # Check if user has already enrolled
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM users WHERE email = ?", (session['user_email'],))
        enrollment_count = cur.fetchone()[0]
        
        if enrollment_count > 0:
            flash('Enrollment already completed! This account has already been enrolled in the system.', 'warning')
            return redirect(url_for('user_dashboard'))
    
    user_name = session.get('user_name', 'User')
    profile_picture_url = None
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?", 
                   (session['user_email'],))
        profile_data = cur.fetchone()
        
        if profile_data:
            user_name = profile_data[0] if profile_data[0] else session['user_name']
            profile_picture_url = url_for('get_profile_picture') if profile_data[1] is not None else None
    
    return render_template('register.html', 
                          user_name=user_name,
                          user_email=session['user_email'],
                          profile_picture=profile_picture_url)

@app.route('/submit_registration', methods=['POST'])
def submit_registration():
    """Handle candidate registration submission with face images"""
    if 'user_email' not in session:
        flash('Please log in first.', 'error')
        return redirect(url_for('login'))
    
    # Check if user has already enrolled before processing submission
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM users WHERE email = ?", (session['user_email'],))
        enrollment_count = cur.fetchone()[0]
        
        if enrollment_count > 0:
            flash('Enrollment already exists! This account has already been enrolled in the system.', 'error')
            return redirect(url_for('user_dashboard'))
    
    try:
        # Get form data
        name = request.form.get('name')
        lastname = request.form.get('lastname')
        nic = request.form.get('nic')
        # Use logged-in user's email instead of form email to prevent duplicates
        email = session['user_email']
        program = request.form.get('program')
        contact = request.form.get('contact')
        
        # Get base64 encoded images
        image1 = request.form.get('image1')
        image2 = request.form.get('image2')
        image3 = request.form.get('image3')
        image4 = request.form.get('image4')

        # Convert base64 images to binary
        image1_binary = decode_base64_image(image1)
        image2_binary = decode_base64_image(image2)
        image3_binary = decode_base64_image(image3)
        image4_binary = decode_base64_image(image4)
        
        # Validate all images are present
        if not all([image1_binary, image2_binary, image3_binary, image4_binary]):
            flash('All 4 face images are required.', 'error')
            return redirect(url_for('register'))

        model = get_face_model()
        if model is None:
            flash('Face recognition engine is unavailable. Please try again shortly.', 'error')
            return redirect(url_for('register'))

        enrollment_result = build_enrollment_embedding(
            [image1_binary, image2_binary, image3_binary, image4_binary],
            model,
            minimum_required=3,
        )
        enrollment_embedding = enrollment_result['embedding']
        if enrollment_embedding is None:
            flash(
                (
                    'Enrollment requires at least 3 valid single-face captures with clear detection '
                    f'and alignment. Only {enrollment_result["valid_count"]} valid capture(s) were accepted.'
                ),
                'error'
            )
            return redirect(url_for('register'))
        
        # Insert into database
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute('''INSERT INTO users 
                          (name, lastname, nic, email, program, contact, image1, image2, image3, image4,
                           face_embedding, embedding_model, embedding_created_at) 
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                       (name, lastname, nic, email, program, contact, 
                        image1_binary, image2_binary, image3_binary, image4_binary,
                        embedding_to_blob(enrollment_embedding),
                        get_model_signature(model),
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
            conn.commit()

        log_user_activity(email, 'face_enrolled', 'Completed face enrollment with embedding generation', 'fa-camera')
        
        # Send confirmation email
        try:
            msg = Message(
                subject='RegFace - Registration Successful',
                recipients=[email],
                html=f'''
                <html>
                    <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #f4f4f4;">
                        <div style="max-width: 600px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                            <h2 style="color: #2c3e50; text-align: center; border-bottom: 3px solid #3498db; padding-bottom: 15px;">
                                <span style="color: #3498db;">RegFace</span> Registration Confirmation
                            </h2>
                            <p style="color: #555; font-size: 16px; margin-top: 20px;">Dear {name} {lastname},</p>
                            <p style="color: #555; font-size: 16px;">
                                Congratulations! Your registration with RegFace has been completed successfully.
                            </p>
                            <div style="background-color: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #27ae60; margin: 20px 0;">
                                <h3 style="color: #27ae60; margin-top: 0;">✓ Registration Details</h3>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Name:</strong> {name} {lastname}</p>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>NIC:</strong> {nic}</p>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Email:</strong> {email}</p>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Program:</strong> {program}</p>
                                <p style="color: #555; font-size: 14px; margin: 5px 0;"><strong>Contact:</strong> {contact}</p>
                            </div>
                            <p style="color: #555; font-size: 16px;">
                                Your facial recognition data has been securely enrolled in our system. You can now use our face recognition services.
                            </p>
                            <div style="text-align: center; margin: 30px 0;">
                                <a href="http://localhost:5000/user_dashboard" style="display: inline-block; background-color: #3498db; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; font-weight: bold;">
                                    Go to Dashboard
                                </a>
                            </div>
                            <p style="color: #555; font-size: 14px;">
                                If you have any questions or need assistance, please don't hesitate to contact our support team.
                            </p>
                            <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">
                            <p style="color: #999; font-size: 12px; text-align: center;">
                                Thank you for choosing RegFace!<br>
                                This is an automated message from RegFace. Please do not reply to this email.<br>
                                For support, contact us at <a href="mailto:regface4@gmail.com" style="color: #3498db;">regface4@gmail.com</a>
                            </p>
                        </div>
                    </body>
                </html>
                '''
            )
            mail.send(msg)
            print(f"Confirmation email sent to {email}")
        except Exception as email_error:
            print(f"Error sending confirmation email: {email_error}")
            # Don't fail the registration if email fails
        
        flash('Registration completed successfully! Your face data has been enrolled. A confirmation email has been sent.', 'success')
        return redirect(url_for('user_dashboard'))
        
    except Exception as e:
        flash(f'An error occurred during registration. Please try again.', 'error')
        print(f"Registration error: {e}")
        return redirect(url_for('register'))


@app.route('/face_verification')
@app.route('/admin_face_verification')
def face_verification():
    """Face verification page restricted to admins."""
    if not session.get('admin_logged_in'):
        if 'user_email' in session:
            flash('Face verification is managed by admin accounts only.', 'warning')
            return redirect(url_for('user_dashboard'))
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))

    model = get_face_model()
    model_info = model.get_model_info() if model else {'model_type': 'Unavailable'}

    return render_template(
        'face_verification.html',
        admin_email=session.get('admin_email', 'admin@regface.com'),
        model_type=model_info.get('model_type', 'Unavailable'),
        threshold=FACE_MATCH_THRESHOLD,
        margin_threshold=FACE_MATCH_MARGIN,
        stability_window=FACE_STABILITY_WINDOW,
        stability_required=FACE_STABILITY_REQUIRED,
    )


@app.route('/api/get_candidate_details', methods=['GET'])
def api_get_candidate_details():
    """Return full registration data for a verified candidate (admin only)."""
    if not session.get('admin_logged_in'):
        return jsonify({'error': 'Admin authorization required'}), 403

    email = request.args.get('email', '').strip()
    if not email:
        return jsonify({'error': 'Email required'}), 400

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        user = cur.execute(
            """SELECT id, name, lastname, nic, email, program, contact,
                      last_verified_at, embedding_created_at, image1
               FROM users WHERE email = ?""",
            (email,)
        ).fetchone()

        if not user:
            return jsonify({'found': False, 'error': 'Candidate not found'}), 404

        profile = cur.execute(
            "SELECT profile_picture FROM user_profiles WHERE user_email = ?",
            (email,)
        ).fetchone()

        profile_image = None
        if profile and profile['profile_picture']:
            profile_image = base64.b64encode(profile['profile_picture']).decode('utf-8')
        elif user['image1']:
            profile_image = base64.b64encode(user['image1']).decode('utf-8')

        return jsonify({
            'found': True,
            'id': user['id'],
            'name': user['name'] or '',
            'lastname': user['lastname'] or '',
            'full_name': f"{user['name'] or ''} {user['lastname'] or ''}".strip(),
            'nic': user['nic'] or 'N/A',
            'email': user['email'],
            'program': user['program'] or 'N/A',
            'contact': user['contact'] or 'N/A',
            'registration_date': user['embedding_created_at'] or 'N/A',
            'last_verified_at': user['last_verified_at'] or 'Never',
            'profile_image': profile_image,
        })


@app.route('/api/face_authenticate', methods=['POST'])
def api_face_authenticate():
    """Authenticate a captured face against enrolled users with stable multi-frame verification."""
    if not session.get('admin_logged_in'):
        return jsonify({
            'authenticated': False,
            'status': 'Unknown',
            'error': 'Admin authorization required'
        }), 403

    admin_email = session.get('admin_email', 'admin@regface.com')
    buffer_state = get_temporal_buffer(admin_email)

    if request.form.get('reset') == '1':
        buffer_state.reset()

    model = get_face_model()
    if model is None:
        return jsonify({
            'authenticated': False,
            'status': 'Unknown',
            'identity': None,
            'confidence': 0.0,
            'error': _face_model_error or 'Face recognition engine unavailable on server'
        }), 503

    threshold = request.form.get('threshold', type=float)
    threshold = threshold if threshold is not None else FACE_MATCH_THRESHOLD
    threshold = max(0.4, min(0.95, threshold))

    image_data = request.form.get('image', '')
    image_bytes = decode_base64_image(image_data)
    if image_bytes is None:
        return jsonify({
            'authenticated': False,
            'status': 'Unknown',
            'identity': None,
            'confidence': 0.0,
            'error': 'Invalid image payload'
        }), 400

    frame = image_bytes_to_frame(image_bytes)
    if frame is None:
        return jsonify({
            'authenticated': False,
            'status': 'Unknown',
            'identity': None,
            'confidence': 0.0,
            'error': 'Could not decode image'
        }), 400

    query_result = model.process_image(frame, require_single_face=True)
    detection_debug = dict(query_result.detection_debug or {})
    valid_face_count = int(detection_debug.get('valid_count', len(query_result.faces)))
    raw_face_count = int(detection_debug.get('raw_count', valid_face_count))
    detection_debug.setdefault('valid_count', valid_face_count)
    detection_debug.setdefault('raw_count', raw_face_count)

    detected_faces_payload = []
    for face in query_result.faces:
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        detected_faces_payload.append({
            'bbox': [x1, y1, x2, y2],
            'confidence': float(face.probability),
        })

    print(
        '[FACE_AUTH DEBUG] raw_detections=', raw_face_count,
        'valid_detections=', valid_face_count,
        'raw_confidences=', detection_debug.get('raw_confidences', []),
        'valid_confidences=', detection_debug.get('valid_confidences', []),
    )

    if query_result.status != 'SUCCESS':
        buffer_state.reset()
        response_status = 'Unknown'
        if query_result.status == 'MULTIPLE_FACES':
            response_status = 'Ambiguous'
        return jsonify({
            'authenticated': False,
            'stable': False,
            'status': response_status,
            'identity': None,
            'confidence': 0.0,
            'threshold': float(threshold),
            'margin_threshold': float(FACE_MATCH_MARGIN),
            'frame_status': query_result.status,
            'reason': query_result.message,
            'multiple_valid_faces': bool(valid_face_count > 1),
            'raw_face_count': int(raw_face_count),
            'valid_face_count': int(valid_face_count),
            'detected_faces': detected_faces_payload,
            'detection_debug': detection_debug,
            'stability': {
                'votes': 0,
                'required': FACE_STABILITY_REQUIRED,
                'window': FACE_STABILITY_WINDOW,
            }
        })

    query_embedding = np.asarray(query_result.embedding, dtype=np.float32).flatten()

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        users = cur.execute(
            """SELECT id, email, name, lastname, face_embedding, embedding_model, image1, image2, image3, image4
               FROM users"""
        ).fetchall()

        if not users:
            buffer_state.reset()
            return jsonify({
                'authenticated': False,
                'stable': False,
                'status': 'Unknown',
                'identity': None,
                'confidence': 0.0,
                'threshold': float(threshold),
                'margin_threshold': float(FACE_MATCH_MARGIN),
                'reason': 'No enrolled users found. Complete user face registration first.'
            }), 400

        candidate_scores = []
        for user in users:
            stored_embedding = ensure_stored_user_embedding(cur, user, model)
            if stored_embedding is None:
                continue

            score = model.calculate_similarity(query_embedding, stored_embedding)
            candidate_scores.append({
                'user': user,
                'score': float(score),
            })

        conn.commit()

    if not candidate_scores:
        buffer_state.reset()
        return jsonify({
            'authenticated': False,
            'stable': False,
            'status': 'Unknown',
            'identity': None,
            'confidence': 0.0,
            'threshold': float(threshold),
            'margin_threshold': float(FACE_MATCH_MARGIN),
            'reason': 'No valid enrolled embeddings are available for the current deep-learning model.'
        }), 400

    candidate_scores.sort(key=lambda item: item['score'], reverse=True)
    top1 = candidate_scores[0]
    top2 = candidate_scores[1] if len(candidate_scores) > 1 else None

    top1_user = top1['user']
    top1_email = top1_user['email']
    top1_name = build_identity_label(top1_user)
    top1_score = float(top1['score'])
    top2_score = float(top2['score']) if top2 else 0.0
    top2_user = top2['user'] if top2 else None
    top2_name = build_identity_label(top2_user) if top2_user else None
    margin = top1_score - top2_score if top2 else top1_score

    if top1_score >= threshold and margin >= FACE_MATCH_MARGIN:
        frame_status = 'Verified'
        observation = FrameObservation(
            status='Verified',
            identity=top1_name,
            email=top1_email,
            confidence=top1_score,
            margin=margin,
        )
    elif top1_score >= threshold:
        frame_status = 'Ambiguous'
        observation = FrameObservation(
            status='Ambiguous',
            identity=top1_name,
            email=top1_email,
            confidence=top1_score,
            margin=margin,
        )
    else:
        frame_status = 'Unknown'
        observation = FrameObservation(
            status='Unknown',
            identity=None,
            email=None,
            confidence=top1_score,
            margin=margin,
        )

    buffer_state.add(observation)
    summary = buffer_state.summarize()

    closest_match = {
        'email': top1_email,
        'name': top1_name,
        'confidence': top1_score,
        'margin': float(margin),
    }
    second_match = {
        'email': top2_user['email'],
        'name': top2_name,
        'confidence': top2_score,
    } if top2_user else None

    stable_reason = 'Collecting stable frames before finalizing verification.'
    identity = None
    matched_user = None
    authenticated = False
    response_status = 'Pending'
    confidence = top1_score

    if summary['stable']:
        response_status = summary['status']
        identity = summary['identity']
        confidence = float(summary['confidence'])

        if summary['status'] == 'Verified':
            authenticated = True
            matched_user = {
                'email': summary['email'],
                'name': summary['identity'],
            }
            stable_reason = 'Identity verified from stable multi-frame consensus.'
        elif summary['status'] == 'Ambiguous':
            identity = top1_name
            stable_reason = (
                'Ambiguous identity: the best match exceeded the threshold, '
                'but separation from the second-best match stayed below the margin.'
            )
        else:
            stable_reason = 'Unknown face: no stable verified identity passed the threshold.'
    else:
        if frame_status == 'Verified':
            stable_reason = f'Collecting stable frames before confirming {top1_name}.'
        elif frame_status == 'Ambiguous':
            stable_reason = 'High similarity but low margin. Collecting more frames to avoid identity switching.'
        else:
            stable_reason = 'No verified identity yet. Continue presenting one clear face to the camera.'

    if buffer_state.should_emit(summary):
        if summary['status'] == 'Verified':
            with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
                cur = conn.cursor()
                cur.execute(
                    "UPDATE users SET last_verified_at = ? WHERE email = ?",
                    (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), summary['email'])
                )
                conn.commit()

            with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn2:
                conn2.cursor().execute(
                    """INSERT INTO verification_logs
                       (user_email, admin_email, verification_status, similarity_score, remarks)
                       VALUES (?, ?, ?, ?, ?)""",
                    (summary['email'], admin_email, 'Verified',
                     round(float(summary['confidence']), 4), 'Access Granted')
                )
                conn2.commit()

            log_auth_attempt(
                admin_email,
                'AUTH_SUCCESS',
                summary['confidence'],
                image_bytes=image_bytes,
                detected_email=summary['email']
            )
            log_user_activity(
                admin_email,
                'face_auth_success',
                f'Admin verified {summary["email"]} with stable confidence {summary["confidence"]:.3f}',
                'fa-user-check'
            )
            if summary['email']:
                log_user_activity(
                    summary['email'],
                    'face_verified_by_admin',
                    f'Identity verified by admin with stable confidence {summary["confidence"]:.3f}',
                    'fa-user-check'
                )
        elif summary['status'] == 'Ambiguous':
            log_auth_attempt(
                admin_email,
                'AMBIGUOUS_IDENTITY',
                summary['confidence'],
                image_bytes=image_bytes,
                detected_email=top1_email
            )
            log_user_activity(
                admin_email,
                'face_auth_failed',
                'Admin verification flagged an ambiguous identity match',
                'fa-user-times'
            )
        elif summary['status'] == 'Unknown':
            log_auth_attempt(
                admin_email,
                'AUTH_FAILED',
                summary['confidence'],
                image_bytes=image_bytes
            )
            log_user_activity(
                admin_email,
                'face_auth_failed',
                'Admin verification failed: unknown identity',
                'fa-user-times'
            )

    return jsonify({
        'authenticated': authenticated,
        'stable': bool(summary['stable']),
        'status': response_status,
        'identity': identity,
        'confidence': float(confidence),
        'threshold': float(threshold),
        'margin_threshold': float(FACE_MATCH_MARGIN),
        'reason': stable_reason,
        'frame_status': frame_status,
        'frame_confidence': float(top1_score),
        'frame_margin': float(margin),
        'multiple_valid_faces': bool(valid_face_count > 1),
        'raw_face_count': int(raw_face_count),
        'valid_face_count': int(valid_face_count),
        'detected_faces': detected_faces_payload,
        'detection_debug': detection_debug,
        'matched_user': matched_user,
        'closest_match': closest_match,
        'second_match': second_match,
        'stability': {
            'votes': int(summary['votes']),
            'required': int(summary['required_votes']),
            'window': int(summary['window_size']),
        },
    })


@app.route('/admin_face_logs')
def admin_face_logs():
    """Admin page for reviewing face authentication logs."""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        logs = cur.execute(
            """SELECT l.id, l.user_email, l.detected_email, l.timestamp, l.status,
                      l.confidence, l.model_type, u.name, u.lastname,
                      CASE WHEN l.image IS NOT NULL THEN 1 ELSE 0 END as has_image
               FROM auth_logs l
               LEFT JOIN users u ON l.detected_email = u.email
               ORDER BY l.timestamp DESC
               LIMIT 500"""
        ).fetchall()

        cur.execute("SELECT COUNT(*) FROM auth_logs")
        total_logs = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM auth_logs WHERE status = 'AUTH_SUCCESS'")
        successful_logs = cur.fetchone()[0]

    return render_template(
        'admin_face_logs.html',
        logs=logs,
        total_logs=total_logs,
        successful_logs=successful_logs,
        failed_logs=total_logs - successful_logs,
    )


@app.route('/admin_auth_log_image/<int:log_id>')
def admin_auth_log_image(log_id):
    """Serve saved authentication snapshot for admins."""
    if not session.get('admin_logged_in'):
        return jsonify({'error': 'Unauthorized'}), 401

    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT image FROM auth_logs WHERE id = ?", (log_id,))
        result = cur.fetchone()

    if not result or not result[0]:
        return jsonify({'error': 'Image not found'}), 404

    return Response(result[0], mimetype='image/jpeg')

@app.route('/feedback', methods=['GET'])
def feedback():
    """Feedback page"""
    user_name = session.get('user_name', 'User')
    profile_picture_url = None
    
    if 'user_email' in session:
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute("SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?", 
                       (session['user_email'],))
            profile_data = cur.fetchone()
            
            if profile_data:
                user_name = profile_data[0] if profile_data[0] else session['user_name']
                profile_picture_url = url_for('get_profile_picture') if profile_data[1] is not None else None
    
    return render_template('feedback.html', 
                          user_name=user_name,
                          profile_picture=profile_picture_url)

@app.route('/view_feedback')
def view_feedback():
    """Admin page to view all feedback submissions"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    # Get all feedback from database
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("""SELECT id, name, role, speed_rating, clarity_rating, suggestions, 
                             contact_email, submitted_on 
                      FROM feedback ORDER BY id DESC""")
        feedbacks = cur.fetchall()
        
        # Get feedback statistics
        cur.execute("SELECT COUNT(*) FROM feedback")
        total_feedback = cur.fetchone()[0]
        
        cur.execute("SELECT AVG(speed_rating) FROM feedback")
        avg_speed = cur.fetchone()[0]
        avg_speed = round(avg_speed, 1) if avg_speed else 0
        
        cur.execute("SELECT AVG(clarity_rating) FROM feedback")
        avg_clarity = cur.fetchone()[0]
        avg_clarity = round(avg_clarity, 1) if avg_clarity else 0
    
    return render_template('view_feedback.html', 
                          feedbacks=feedbacks,
                          total_feedback=total_feedback,
                          avg_speed=avg_speed,
                          avg_clarity=avg_clarity)

@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    """Handle feedback submission"""
    try:
        # Get form data
        name = request.form.get('name', '').strip()
        role = request.form.get('role', '').strip()
        speed_rating = request.form.get('speed_rating', '').strip()
        clarity_rating = request.form.get('clarity_rating', '').strip()
        suggestions = request.form.get('suggestions', '').strip()
        contact_email = request.form.get('contact', '').strip()
        
        # Validate required fields
        if not role or not speed_rating or not clarity_rating or not suggestions:
            flash('Please fill in all required fields.', 'error')
            return redirect(url_for('feedback'))
        
        # Validate ratings are integers between 1 and 5
        try:
            speed_rating = int(speed_rating)
            clarity_rating = int(clarity_rating)
            
            if not (1 <= speed_rating <= 5) or not (1 <= clarity_rating <= 5):
                flash('Invalid rating values. Please select ratings between 1 and 5.', 'error')
                return redirect(url_for('feedback'))
        except ValueError:
            flash('Invalid rating format. Please select valid ratings.', 'error')
            return redirect(url_for('feedback'))
        
        # Insert feedback into database
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute('''INSERT INTO feedback 
                          (name, role, speed_rating, clarity_rating, suggestions, contact_email) 
                          VALUES (?, ?, ?, ?, ?, ?)''',
                       (name if name else None, role, speed_rating, clarity_rating, suggestions, 
                        contact_email if contact_email else None))
            conn.commit()
        
        # Log feedback submission (use contact_email if provided, else try session)
        if 'user_email' in session:
            log_user_activity(session['user_email'], 'feedback_submitted', 'Submitted feedback to system', 'fa-comment-dots')
        
        flash('Thank you for your feedback! Your response has been submitted successfully.', 'success')
        return redirect(url_for('feedback'))
        
    except Exception as e:
        flash(f'An error occurred while submitting your feedback. Please try again.', 'error')
        print(f"Feedback submission error: {e}")  # Log error for debugging
        return redirect(url_for('feedback'))

@app.route('/user_profile', methods=['GET', 'POST'])
def user_profile():
    """User profile page"""
    if 'user_email' not in session:
        flash('Please log in first.', 'error')
        return redirect(url_for('login'))
    
    user_email = session['user_email']
    
    if request.method == 'POST':
        try:
            # Get form data
            full_name = request.form.get('full_name', '').strip()
            date_of_birth = request.form.get('date_of_birth', '').strip()
            gender = request.form.get('gender', '').strip()
            phone = request.form.get('phone', '').strip()
            address = request.form.get('address', '').strip()
            city = request.form.get('city', '').strip()
            country = request.form.get('country', '').strip()
            bio = request.form.get('bio', '').strip()
            
            # Handle profile picture upload
            profile_picture = None
            if 'profile_picture' in request.files:
                file = request.files['profile_picture']
                if file and file.filename != '':
                    profile_picture = file.read()
            
            with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
                cur = conn.cursor()
                
                # Check if profile exists
                cur.execute("SELECT * FROM user_profiles WHERE user_email = ?", (user_email,))
                existing_profile = cur.fetchone()
                
                if existing_profile:
                    # Update existing profile
                    if profile_picture:
                        cur.execute('''UPDATE user_profiles 
                                     SET full_name=?, date_of_birth=?, gender=?, phone=?, 
                                         address=?, city=?, country=?, bio=?, profile_picture=?,
                                         updated_on=CURRENT_TIMESTAMP
                                     WHERE user_email=?''',
                                   (full_name, date_of_birth, gender, phone, address, city, 
                                    country, bio, profile_picture, user_email))
                    else:
                        cur.execute('''UPDATE user_profiles 
                                     SET full_name=?, date_of_birth=?, gender=?, phone=?, 
                                         address=?, city=?, country=?, bio=?,
                                         updated_on=CURRENT_TIMESTAMP
                                     WHERE user_email=?''',
                                   (full_name, date_of_birth, gender, phone, address, city, 
                                    country, bio, user_email))
                else:
                    # Insert new profile
                    cur.execute('''INSERT INTO user_profiles 
                                 (user_email, full_name, date_of_birth, gender, phone, 
                                  address, city, country, bio, profile_picture) 
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                               (user_email, full_name, date_of_birth, gender, phone, 
                                address, city, country, bio, profile_picture))
                
                # Update phone in accounts table if provided
                if phone:
                    cur.execute("UPDATE accounts SET phone = ? WHERE email = ?", (phone, user_email))
                
                conn.commit()
            
            # Log profile update activity
            log_user_activity(user_email, 'profile_update', 'Updated profile information', 'fa-user-edit')
            
            flash('Profile updated successfully!', 'success')
            return redirect(url_for('user_profile'))
            
        except Exception as e:
            flash('An error occurred while updating your profile. Please try again.', 'error')
            print(f"Profile update error: {e}")
            return redirect(url_for('user_profile'))
    
    # GET request - fetch profile data
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM user_profiles WHERE user_email = ?", (user_email,))
        profile = cur.fetchone()
    
    profile_data = {}
    user_name = session['user_name']
    profile_picture_url = None
    
    if profile:
        profile_data = {
            'full_name': profile[2],
            'date_of_birth': profile[3],
            'gender': profile[4],
            'phone': profile[5],
            'address': profile[6],
            'city': profile[7],
            'country': profile[8],
            'bio': profile[9],
            'has_picture': profile[10] is not None
        }
        user_name = profile[2] if profile[2] else session['user_name']
        profile_picture_url = url_for('get_profile_picture') if profile[10] is not None else None
    
    return render_template('user_profile.html', 
                          user_name=user_name,
                          user_email=user_email,
                          profile=profile_data,
                          profile_picture=profile_picture_url)

@app.route('/get_profile_picture')
def get_profile_picture():
    """Serve profile picture"""
    if 'user_email' not in session:
        return redirect(url_for('login'))
    
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT profile_picture FROM user_profiles WHERE user_email = ?", 
                   (session['user_email'],))
        result = cur.fetchone()
    
    if result and result[0]:
        return Response(result[0], mimetype='image/jpeg')
    else:
        # Return default avatar
        return redirect(url_for('static', filename='images/default-avatar.png'))

# ------------------- Main Execution -------------------
if __name__ == '__main__':
    init_db()  # Initialize database tables on startup
    app.run(debug=True, host='0.0.0.0', port=5000)





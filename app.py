from flask import Flask, render_template, request, redirect, url_for, flash, session
import sqlite3
import os
import cv2
import time
import hashlib

# ------------------- App Configuration -------------------
app = Flask(__name__)
app.secret_key = "regface_secret_key"
DB_NAME = "database.db"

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
            image4 BLOB
        )''')

        # Table for login accounts
        cur.execute('''CREATE TABLE IF NOT EXISTS accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password TEXT NOT NULL
        )''')
        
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

        conn.commit()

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

@app.route('/contact')
def contact():
    """Contact page"""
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
            flash('Login successful!', 'success')
            return redirect(url_for('user_dashboard'))
        else:
            flash('Invalid credentials. Please try again.', 'error')
    
    return render_template('login.html')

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
            flash('Admin login successful!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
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
        
        flash('Account created successfully! Please login.', 'success')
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
        
        # Calculate profile completion dynamically
        profile_completion = calculate_profile_completion(session['user_email'])
        
        # Get user profile data for sidebar
        cur.execute("SELECT full_name, profile_picture FROM user_profiles WHERE user_email = ?", 
                   (session['user_email'],))
        profile_data = cur.fetchone()
        
        user_name = profile_data[0] if profile_data and profile_data[0] else session['user_name']
        has_profile_picture = profile_data and profile_data[1] is not None
    
    return render_template('user_dashboard.html', 
                          user_name=user_name,
                          user_email=session['user_email'],
                          registration_count=registration_count,
                          profile_completion=profile_completion,
                          profile_picture=url_for('get_profile_picture') if has_profile_picture else None)

@app.route('/admin_dashboard')
def admin_dashboard():
    """Admin dashboard after login"""
    if not session.get('admin_logged_in'):
        flash('Please log in as admin first.', 'error')
        return redirect(url_for('admin_login'))
    
    # Get admin stats
    with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
        cur = conn.cursor()
        
        # Get total registrations
        cur.execute("SELECT COUNT(*) FROM users")
        total_registrations = cur.fetchone()[0]
        
        # Get total accounts
        cur.execute("SELECT COUNT(*) FROM accounts")
        total_accounts = cur.fetchone()[0]
        
        # Get all users for display in table
        cur.execute("SELECT id, name, lastname, nic, email, program, contact FROM users ORDER BY id DESC")
        users = cur.fetchall()
        
        # Get recent registrations
        cur.execute("SELECT name, lastname, email, program FROM users ORDER BY id DESC LIMIT 5")
        recent_registrations = cur.fetchall()
        
        # Get recent accounts
        cur.execute("SELECT email, phone FROM accounts ORDER BY id DESC LIMIT 5")
        recent_accounts = cur.fetchall()
    
    return render_template('admin_dashboard.html',
                          total_registrations=total_registrations,
                          total_accounts=total_accounts,
                          users=users,
                          recent_registrations=recent_registrations,
                          recent_accounts=recent_accounts)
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
        import base64
        
        def base64_to_binary(base64_string):
            if base64_string and ',' in base64_string:
                return base64.b64decode(base64_string.split(',')[1])
            return None
        
        image1_binary = base64_to_binary(image1)
        image2_binary = base64_to_binary(image2)
        image3_binary = base64_to_binary(image3)
        image4_binary = base64_to_binary(image4)
        
        # Validate all images are present
        if not all([image1_binary, image2_binary, image3_binary, image4_binary]):
            flash('All 4 face images are required.', 'error')
            return redirect(url_for('register'))
        
        # Insert into database
        with sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False) as conn:
            cur = conn.cursor()
            cur.execute('''INSERT INTO users 
                          (name, lastname, nic, email, program, contact, image1, image2, image3, image4) 
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                       (name, lastname, nic, email, program, contact, 
                        image1_binary, image2_binary, image3_binary, image4_binary))
            conn.commit()
        
        flash('Registration completed successfully! Your face data has been enrolled.', 'success')
        return redirect(url_for('user_dashboard'))
        
    except Exception as e:
        flash(f'An error occurred during registration. Please try again.', 'error')
        print(f"Registration error: {e}")
        return redirect(url_for('register'))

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
                
                conn.commit()
            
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
        from flask import Response
        return Response(result[0], mimetype='image/jpeg')
    else:
        # Return default avatar
        return redirect(url_for('static', filename='images/default-avatar.png'))

# ------------------- Main Execution -------------------
if __name__ == '__main__':
    init_db()  # Initialize database tables on startup
    app.run(debug=True, host='0.0.0.0', port=5000)



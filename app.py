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
        
        # Get verification count (placeholder)
        verification_count = 0
        
        # Get profile completion percentage (placeholder)
        profile_completion = "75%"
        
        # Get support tickets count (placeholder)
        support_tickets = 0
    
    return render_template('user_dashboard.html', 
                          user_name=session['user_name'],
                          user_email=session['user_email'],
                          registration_count=registration_count,
                          verification_count=verification_count,
                          profile_completion=profile_completion,
                          support_tickets=support_tickets)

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

# ------------------- Main Execution -------------------
if __name__ == '__main__':
    init_db()  # Initialize database tables on startup
    app.run(debug=True, host='0.0.0.0', port=5000)



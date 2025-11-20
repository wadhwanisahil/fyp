# RegFace - Setup Guide for New Features

## Features Added

✅ **Forgot Password Functionality**
- Email-based password reset with 6-digit code
- Code expires after 15 minutes
- Secure token storage in database

✅ **Google Sign-In Integration**
- One-click login with Google account
- Available on both login and signup pages
- Automatic account creation for new Google users

## Setup Instructions

### 1. Install Required Packages

Run the following command to install new dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configure Gmail for Sending Emails

To enable the forgot password feature, you need to set up Gmail with an App Password:

#### Steps to Create Gmail App Password:

1. Go to your Google Account: https://myaccount.google.com/
2. Click on **Security** in the left sidebar
3. Enable **2-Step Verification** (if not already enabled)
4. After enabling 2FA, go back to Security
5. Click on **App passwords**
6. Select app: **Mail**
7. Select device: **Other (Custom name)** → Enter "RegFace"
8. Click **Generate**
9. Copy the 16-character password (it will look like: `xxxx xxxx xxxx xxxx`)

#### Update app.py with your credentials:

Open `app.py` and replace these lines (around line 18-19):

```python
app.config['MAIL_USERNAME'] = 'memonhuzaifa740@gmail.com'  # Your Gmail
app.config['MAIL_PASSWORD'] = 'your_app_password_here'  # Paste the 16-char password here
```

**Example:**
```python
app.config['MAIL_USERNAME'] = 'memonhuzaifa740@gmail.com'
app.config['MAIL_PASSWORD'] = 'abcd efgh ijkl mnop'  # No spaces in actual usage
```

### 3. Configure Google OAuth (Optional but Recommended)

To enable Google Sign-In, you need to create a Google Cloud Project:

#### Steps to Get Google Client ID:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select an existing one
3. Go to **APIs & Services** → **Credentials**
4. Click **Create Credentials** → **OAuth 2.0 Client ID**
5. Configure OAuth consent screen if not done:
   - Application name: RegFace
   - Authorized domains: localhost (for testing)
6. Application type: **Web application**
7. Authorized JavaScript origins:
   - `http://localhost:5000`
   - `http://127.0.0.1:5000`
8. Authorized redirect URIs:
   - `http://localhost:5000/google_login`
   - `http://127.0.0.1:5000/google_login`
9. Click **Create** and copy the **Client ID**

#### Update the Client ID in your code:

**In app.py** (around line 28):
```python
GOOGLE_CLIENT_ID = 'your-actual-client-id.apps.googleusercontent.com'
```

**In templates/login.html** (around line 415):
```html
<div id="g_id_onload"
     data-client_id="your-actual-client-id.apps.googleusercontent.com"
     data-callback="handleGoogleLogin"
```

**In templates/register_account.html** (around line 485):
```html
<div id="g_id_onload"
     data-client_id="your-actual-client-id.apps.googleusercontent.com"
     data-callback="handleGoogleSignup"
```

Replace `your-actual-client-id.apps.googleusercontent.com` with your actual Client ID in all three places.

### 4. Database Migration

The database will automatically update with new tables when you run the app for the first time after these changes:

- `password_reset_tokens` - Stores password reset codes
- `accounts` table updated with `google_id` and `auth_method` columns

### 5. Run the Application

```bash
python app.py
```

The app will be available at: http://localhost:5000

## Testing the Features

### Test Forgot Password:

1. Go to http://localhost:5000/login
2. Click "Forgot Password?"
3. Enter a registered email address
4. Check your email for the 6-digit code
5. Enter the code and create a new password

### Test Google Sign-In:

1. Go to http://localhost:5000/login or http://localhost:5000/register_account
2. Click the "Sign in with Google" button
3. Choose your Google account
4. You'll be automatically logged in and redirected to the dashboard

## Important Security Notes

⚠️ **For Production:**

1. **Never commit sensitive credentials to Git:**
   - Use environment variables for sensitive data
   - Add `.env` file to `.gitignore`

2. **Recommended changes for production:**
   ```python
   import os
   from dotenv import load_dotenv
   
   load_dotenv()
   
   app.config['MAIL_USERNAME'] = os.getenv('MAIL_USERNAME')
   app.config['MAIL_PASSWORD'] = os.getenv('MAIL_PASSWORD')
   GOOGLE_CLIENT_ID = os.getenv('GOOGLE_CLIENT_ID')
   ```

3. **Use hashed passwords:**
   - Current implementation stores plain text passwords
   - Consider using `werkzeug.security` or `bcrypt` for password hashing

4. **HTTPS in Production:**
   - Always use HTTPS in production
   - Update Google OAuth redirect URIs to use HTTPS

## Troubleshooting

### Email not sending:
- Check if 2-Step Verification is enabled on your Google account
- Verify the App Password is correct (no spaces)
- Check if "Less secure app access" is NOT blocking (App Passwords bypass this)
- Check firewall/antivirus settings

### Google Sign-In not working:
- Verify Client ID is correct in all files
- Check browser console for errors
- Ensure authorized origins match exactly (http://localhost:5000)
- Clear browser cache and cookies

### Database errors:
- Delete `database.db` and restart the app to recreate tables
- Check if all migrations ran successfully

## File Structure

```
FYP-REGFACE/
├── app.py (updated with new routes and email config)
├── requirements.txt (updated with new packages)
├── templates/
│   ├── login.html (updated with forgot password link and Google button)
│   ├── register_account.html (updated with Google button)
│   ├── forgot_password.html (new)
│   └── reset_password.html (new)
└── database.db (auto-updated with new tables)
```

## Support

If you encounter any issues, check:
1. All credentials are correctly configured
2. Required packages are installed
3. Database has proper permissions
4. Firewall/antivirus not blocking connections

For additional help, contact: memonhuzaifa740@gmail.com

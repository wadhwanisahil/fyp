# RegFace Software Flow and Testing Flow

This file explains:
1. What happens when a user registers
2. How face verification is done
3. How to test the full system end-to-end

## 1. User Registration Flow (What Happens)

### Step A: Create login account
- Page/route: `GET/POST /register_account`
- User submits `email`, `phone`, `password`, `confirm`.
- System checks:
  - Password match
  - Email uniqueness in `accounts`
- On success:
  - New row inserted in `accounts`
  - Activity logged in `user_activities` (`account_created`)

### Step B: Login
- Page/route: `GET/POST /login`
- User submits `email` + `password`.
- On success:
  - Session set: `session['user_email']`, `session['user_name']`
  - Activity logged in `user_activities` (`login`)

### Step C: Face enrollment form
- Page/route: `GET /register`
- Requires logged-in session.
- System checks if this email already exists in `users`.
  - If yes: blocks duplicate enrollment.
  - If no: opens registration/enrollment page.

### Step D: Submit enrollment with 4 images
- API/route: `POST /submit_registration`
- Inputs:
  - Personal data (`name`, `lastname`, `nic`, `program`, `contact`)
  - 4 captured images (`image1..image4`) as base64.
- Server processing:
  1. Decode base64 images to binary.
  2. Initialize face model (`get_face_model()`).
  3. Build one robust enrollment embedding from all images:
     - `generate_embedding_from_bytes(...)`
     - `build_enrollment_embedding(...)`
     - `aggregate_embeddings(...)`
  4. Insert into `users`:
     - raw images (`image1..image4`)
     - `face_embedding` (serialized)
     - `embedding_model`
     - `embedding_created_at`
  5. Activity logged in `user_activities` (`face_enrolled`)
  6. Confirmation email is attempted.

### Data created on successful enrollment
- Table: `users`
  - Identity fields
  - 4 photos
  - Generated face embedding + model metadata
- Table: `user_activities`
  - enrollment activity row

## 2. Face Verification Flow (How Verification Is Done)

### Step A: Open verification page
- Page/route: `GET /admin_face_verification` (also available via `GET /face_verification`)
- Requires admin session (`session['admin_logged_in'] = True`).
- UI shows:
  - Camera selector
  - Threshold slider
  - Start/Stop verification

### Step B: Live frames sent to backend
- Browser captures webcam frame to canvas.
- It sends repeated `POST /api/face_authenticate` requests with:
  - `image` (base64 frame)
  - `threshold` (admin slider value)

### Step C: Backend verification logic
- Route: `POST /api/face_authenticate`
- Checks performed in order:
  1. Admin authenticated by session
  2. Face model available
  3. Image payload valid and decodable
  4. Face embedding generated from frame
  5. At least one enrollment exists in `users`

- Matching logic:
  1. Load all `users` rows.
  2. For each user, get embedding:
     - If `face_embedding` exists -> use it.
     - If missing (legacy row) -> rebuild from stored 4 images using `ensure_stored_user_embedding(...)` and save it.
  3. Compute similarity score (`calculate_similarity(...)`).
  4. Pick highest score (`best_match`).
  5. Success requires:
     - `best_match` exists
     - score >= threshold

- Result statuses:
  - `AUTH_SUCCESS`
  - `AUTH_FAILED`
  - `NO_FACE_DETECTED`

### Step D: Logging and DB updates during verification
- Every attempt stored in `auth_logs` using `log_auth_attempt(...)`:
  - requesting admin email
  - detected/matched email
  - status
  - confidence
  - model type
  - snapshot image (if available)
- On success:
  - `users.last_verified_at` updated for matched candidate
  - activity logged for admin (`face_auth_success`)
  - activity logged for candidate (`face_verified_by_admin`)
- On failure:
  - activity logged for admin (`face_auth_failed`)

### Step E: Admin audit
- Page/route: `GET /admin_face_logs`
- Admin can see:
  - total/success/fail counts
  - per-attempt status and confidence
  - snapshot via `GET /admin_auth_log_image/<log_id>`

## 3. Testing Flow (One End-to-End Test Plan)

Run all tests from `FYP-REGFACE`.

### Environment setup
1. Install deps and create venv:
   - `setup.bat`
2. Start app:
   - `python app.py`
3. Open:
   - `http://localhost:5000`

### Test Case 1: Account registration + login
1. Go to `/register_account`
2. Create a new account
3. Login at `/login`
4. Expected:
   - login success
   - redirected to `/user_dashboard`

### Test Case 2: Enrollment success
1. Go to `/register`
2. Fill personal fields
3. Capture all 4 images
4. Submit
5. Expected:
   - success flash message
   - row created in `users`
   - `face_embedding` not null

### Test Case 3: Verification success (admin flow)
1. Login admin at `/admin_login`
2. Open `/admin_face_verification`
3. Start camera, keep an enrolled candidate face in frame
3. Expected:
   - response shows verified
   - `AUTH_SUCCESS` row added in `auth_logs`
   - `users.last_verified_at` updated for matched candidate

### Test Case 4: Verification blocked for normal user
1. Login as regular user
2. Open `/face_verification`
3. Expected:
   - redirected to `/user_dashboard`
   - warning that verification is admin-only

### Test Case 5: Verification fail (unknown/unenrolled face)
1. Login admin at `/admin_login`
2. Open `/admin_face_verification`
3. Present a face not enrolled in the system
3. Expected:
   - not authenticated
   - status `AUTH_FAILED` in `auth_logs`

### Test Case 6: Verification fail (no clear face)
1. Hide face / blur camera / move out of frame
2. Expected:
   - not authenticated
   - `NO_FACE_DETECTED` in `auth_logs`

### Test Case 7: Admin log review
1. Login admin at `/admin_login`
2. Open `/admin_face_logs`
3. Expected:
   - attempts visible with status, confidence, timestamp
   - snapshot links open for rows with stored images

## 4. Quick Developer Smoke Tests (CLI)

You can run:

```powershell
python -m py_compile app.py face_model.py
.\venv\Scripts\python.exe -c "import app; app.init_db(); print('ok')"
```

Expected:
- No syntax errors
- Prints `ok`

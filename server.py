#!/usr/bin/env python3
"""
ApexCombine AI - Python Backend Server
Serves static web files and provides REST API for storing user registration in CSV,
generating individual athlete telemetry CSV dossiers, and managing sessions.
"""

import http.server
import socketserver
import json
import csv
import os
import sys
import re
import time
import urllib.parse
from datetime import datetime

# Import Python AI Pose Tracker
try:
    from pose_tracker import AthleticPoseTracker
    GLOBAL_TRACKER = AthleticPoseTracker()
except Exception as e:
    print(f"Warning: Could not initialize AthleticPoseTracker: {e}")
    GLOBAL_TRACKER = None

PORT = 8000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
USERS_CSV = os.path.join(DATA_DIR, 'users.csv')
USERS_DIR = os.path.join(DATA_DIR, 'users')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(USERS_DIR, exist_ok=True)

CSV_HEADERS = [
    'User ID', 'Full Name', 'Email', 'Sport', 'Age', 'Gender',
    'Role', 'Registration Date', 'Last Login', 'Sessions Completed', 'Best Combine Score'
]

def ensure_users_csv():
    """Ensure data/users.csv exists with proper headers."""
    if not os.path.exists(USERS_CSV):
        with open(USERS_CSV, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)

def read_users_from_csv():
    """Read all users from data/users.csv into a list of dicts."""
    ensure_users_csv()
    users = []
    try:
        with open(USERS_CSV, 'r', newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('User ID') and row.get('Full Name'):
                    users.append(row)
    except Exception as e:
        print(f"Error reading users.csv: {e}")
    return users

def write_users_to_csv(users):
    """Write all users back to data/users.csv."""
    with open(USERS_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for u in users:
            row = {h: u.get(h, '') for h in CSV_HEADERS}
            writer.writerow(row)

def sanitize_filename(name):
    """Sanitize string for safe filename creation."""
    return re.sub(r'[^a-zA-Z0-9_\-]', '_', name.strip().lower())

def create_individual_user_csv(user):
    """Create or initialize an individual athlete CSV file."""
    safe_name = sanitize_filename(user.get('Full Name', 'athlete'))
    user_id = user.get('User ID', 'APX-00000')
    filename = f"{safe_name}_{user_id}.csv"
    filepath = os.path.join(USERS_DIR, filename)

    if not os.path.exists(filepath):
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
            f.write("APEXCOMBINE AI - ATHLETE INDIVIDUAL DOSSIER & TELEMETRY LOG\n")
            f.write(f"Athlete Name:,{user.get('Full Name', '')}\n")
            f.write(f"Athlete ID:,{user_id}\n")
            f.write(f"Email:,{user.get('Email', '')}\n")
            f.write(f"Primary Sport:,{user.get('Sport', '')}\n")
            f.write(f"Age & Gender:,{user.get('Age', '')} / {user.get('Gender', '')}\n")
            f.write(f"Registered On:,{user.get('Registration Date', now_str)}\n")
            f.write(f"Profile Status:,Active Combine Athlete\n\n")
            f.write("--- COMBINE DRILL SESSIONS & KINEMATICS TELEMETRY ---\n")
            f.write("Session ID,Date & Time,Exercise Drill,Combine Score,Percentile,Primary Metric,Est Power (Watts),L/R Symmetry,Form Score,Biomechanical Notes\n")
    return filename

class ApexHttpHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def _set_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')

    def do_OPTIONS(self):
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        # 1. API: Get all registered users from CSV
        if path == '/api/users':
            users = read_users_from_csv()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({'success': True, 'users': users}).encode('utf-8'))
            return

        # 2. API: Download master users.csv
        elif path == '/api/users-csv':
            ensure_users_csv()
            try:
                with open(USERS_CSV, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', 'attachment; filename="ApexCombine_Users_Directory.csv"')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(content)
                return
            except Exception as e:
                self.send_error(500, f"Error reading users.csv: {e}")
                return

        # 3. API: Download individual user CSV
        elif path == '/api/user-csv':
            user_id = query.get('id', [None])[0]
            user_name = query.get('name', [None])[0]
            matched_file = None

            if user_id:
                for f in os.listdir(USERS_DIR):
                    if f.endswith('.csv') and user_id in f:
                        matched_file = os.path.join(USERS_DIR, f)
                        break
            if not matched_file and user_name:
                safe = sanitize_filename(user_name)
                for f in os.listdir(USERS_DIR):
                    if f.endswith('.csv') and safe in f:
                        matched_file = os.path.join(USERS_DIR, f)
                        break

            if matched_file and os.path.exists(matched_file):
                with open(matched_file, 'rb') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', f'attachment; filename="{os.path.basename(matched_file)}"')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(content)
                return
            else:
                self.send_error(404, "User individual CSV not found")
                return

        # 4. API: Live MJPEG Video Stream
        elif path in ['/video_feed', '/api/camera/stream']:
            if GLOBAL_TRACKER:
                if not GLOBAL_TRACKER.is_running:
                    GLOBAL_TRACKER.start_camera()

                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache, private')
                self.send_header('Pragma', 'no-cache')
                self._set_cors_headers()
                self.end_headers()

                try:
                    while True:
                        frame_bytes = GLOBAL_TRACKER.process_next_frame()
                        if not frame_bytes:
                            time.sleep(0.03)
                            continue
                        self.wfile.write(b'--frame\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n\r\n')
                        self.wfile.write(frame_bytes)
                        self.wfile.write(b'\r\n')
                        time.sleep(0.015)
                except (ConnectionResetError, BrokenPipeError):
                    pass
                except Exception as e:
                    print(f"Streaming error: {e}")
                return
            else:
                self.send_error(503, "Pose tracker not initialized")
                return

        # 5. API: Camera Start
        elif path == '/api/camera/start':
            cam_idx = query.get('index', [0])[0]
            try:
                cam_idx = int(cam_idx)
            except ValueError:
                cam_idx = 0
            ok = GLOBAL_TRACKER.start_camera(cam_idx) if GLOBAL_TRACKER else False
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({
                'success': ok,
                'cameraIndex': GLOBAL_TRACKER.preferred_cam if GLOBAL_TRACKER else cam_idx,
                'running': GLOBAL_TRACKER.is_running if GLOBAL_TRACKER else False,
                'hasMediaPipe': GLOBAL_TRACKER.pose_detector is not None if GLOBAL_TRACKER else False,
                'message': f"Python camera started on index {GLOBAL_TRACKER.preferred_cam}" if ok else "Failed to open camera"
            }).encode('utf-8'))
            return

        # 6. API: Camera Stop
        elif path == '/api/camera/stop':
            if GLOBAL_TRACKER:
                GLOBAL_TRACKER.stop_camera()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({'success': True, 'message': 'Camera stopped'}).encode('utf-8'))
            return

        # 6b. API: Camera Status
        elif path == '/api/camera/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({
                'success': True,
                'running': GLOBAL_TRACKER.is_running if GLOBAL_TRACKER else False,
                'cameraIndex': GLOBAL_TRACKER.preferred_cam if GLOBAL_TRACKER else 0,
                'hasMediaPipe': GLOBAL_TRACKER.pose_detector is not None if GLOBAL_TRACKER else False
            }).encode('utf-8'))
            return

        # 7. API: Camera Status & Live Telemetry
        elif path == '/api/camera/telemetry':
            telemetry = GLOBAL_TRACKER.get_telemetry() if GLOBAL_TRACKER else {}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({'success': True, 'telemetry': telemetry}).encode('utf-8'))
            return

        # 8. API: Set Active Drill
        elif path == '/api/camera/set-drill':
            drill = query.get('drill', ['auto_detect'])[0]
            if GLOBAL_TRACKER:
                GLOBAL_TRACKER.set_drill(drill)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({'success': True, 'drill': drill}).encode('utf-8'))
            return

        # 9. API: Switch Camera Index
        elif path == '/api/camera/switch':
            new_idx = 1 if (GLOBAL_TRACKER and GLOBAL_TRACKER.preferred_cam == 0) else 0
            if GLOBAL_TRACKER:
                GLOBAL_TRACKER.stop_camera()
                ok = GLOBAL_TRACKER.start_camera(new_idx)
            else:
                ok = False
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({
                'success': ok,
                'cameraIndex': GLOBAL_TRACKER.preferred_cam if GLOBAL_TRACKER else new_idx,
                'message': f"Switched to camera index {GLOBAL_TRACKER.preferred_cam if GLOBAL_TRACKER else new_idx}"
            }).encode('utf-8'))
            return

        # 10. API: Reset Current Drill Counters
        elif path == '/api/camera/reset':
            if GLOBAL_TRACKER:
                GLOBAL_TRACKER.rep_count = 0
                GLOBAL_TRACKER.best_jump_inches = 0.0
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({'success': True, 'message': 'Counters reset'}).encode('utf-8'))
            return

        # Default: Serve static files
        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        # 1. API: Register New User & Store Name in CSV
        if path == '/api/register':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode('utf-8'))
            except Exception:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({'success': False, 'message': 'Invalid JSON'}).encode('utf-8'))
                return

            name = (data.get('name') or data.get('fullName') or '').strip()
            email = (data.get('email') or '').strip()
            sport = (data.get('sport') or 'General Athletics').strip()
            age = str(data.get('age') or 18)
            gender = (data.get('gender') or 'Athlete').strip()
            role = (data.get('role') or 'Registered Prospect').strip()

            if not name:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({'success': False, 'message': 'Full Name is required'}).encode('utf-8'))
                return

            users = read_users_from_csv()

            # Check if user with same email exists
            existing = None
            if email:
                for u in users:
                    if u.get('Email', '').lower() == email.lower():
                        existing = u
                        break

            now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            if existing:
                # Update existing user's last login
                existing['Last Login'] = now_str
                write_users_to_csv(users)
                user_record = existing
                action = 'updated_login'
            else:
                # Generate new User ID
                import random
                new_id = f"APX-{random.randint(10000, 99999)}"
                # Ensure unique ID
                existing_ids = {u.get('User ID') for u in users}
                while new_id in existing_ids:
                    new_id = f"APX-{random.randint(10000, 99999)}"

                user_record = {
                    'User ID': new_id,
                    'Full Name': name,
                    'Email': email if email else f"{sanitize_filename(name)}@combine.user",
                    'Sport': sport,
                    'Age': age,
                    'Gender': gender,
                    'Role': role,
                    'Registration Date': now_str,
                    'Last Login': now_str,
                    'Sessions Completed': '0',
                    'Best Combine Score': '0'
                }

                # APPEND TO USERS CSV
                users.append(user_record)
                write_users_to_csv(users)
                action = 'registered_new'

            # Also create/update their individual athlete CSV dossier
            ind_filename = create_individual_user_csv(user_record)

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({
                'success': True,
                'action': action,
                'message': f"Name '{name}' successfully stored in users.csv",
                'user': user_record,
                'usersCsv': 'data/users.csv',
                'individualCsv': f"data/users/{ind_filename}",
                'totalUsers': len(users)
            }).encode('utf-8'))
            return

        # 2. API: Login User
        elif path == '/api/login':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode('utf-8'))
            except Exception:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({'success': False, 'message': 'Invalid JSON'}).encode('utf-8'))
                return

            identifier = (data.get('email') or data.get('id') or data.get('name') or '').strip().lower()
            users = read_users_from_csv()

            matched = None
            for u in users:
                if (u.get('Email', '').lower() == identifier or
                    u.get('User ID', '').lower() == identifier or
                    u.get('Full Name', '').lower() == identifier):
                    matched = u
                    break

            if matched:
                now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                matched['Last Login'] = now_str
                write_users_to_csv(users)
                ind_filename = create_individual_user_csv(matched)

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({
                    'success': True,
                    'message': f"Welcome back, {matched.get('Full Name')}!",
                    'user': matched,
                    'individualCsv': f"data/users/{ind_filename}"
                }).encode('utf-8'))
            else:
                self.send_response(404)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({
                    'success': False,
                    'message': 'Athlete not found in users.csv. Please register as a new athlete.'
                }).encode('utf-8'))
            return

        # 3. API: Record completed workout session into user's individual CSV
        elif path == '/api/record-session':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode('utf-8'))
            except Exception:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({'success': False, 'message': 'Invalid JSON'}).encode('utf-8'))
                return

            user_id = data.get('userId')
            user_name = data.get('userName', 'Athlete')
            session = data.get('session', {})

            # Locate user individual CSV
            safe_name = sanitize_filename(user_name)
            filename = f"{safe_name}_{user_id}.csv" if user_id else f"{safe_name}.csv"
            filepath = os.path.join(USERS_DIR, filename)

            # Ensure file exists
            if not os.path.exists(filepath):
                create_individual_user_csv({'Full Name': user_name, 'User ID': user_id or 'APX-99999'})

            # Append session row
            now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open(filepath, 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow([
                    session.get('id', 'APX-SESS'),
                    now_str,
                    session.get('drillTitle', 'Combine Assessment'),
                    session.get('combineScore', 0),
                    f"{session.get('percentile', 0)}%",
                    session.get('primaryMetric', '-'),
                    session.get('peakPower', 0),
                    f"{session.get('symmetry', 0)}%",
                    f"{session.get('formScore', 0)}%",
                    session.get('coachingQuote', '')
                ])

            # Update users.csv stats
            users = read_users_from_csv()
            for u in users:
                if u.get('User ID') == user_id or u.get('Full Name').lower() == user_name.lower():
                    try:
                        sess_count = int(u.get('Sessions Completed', 0)) + 1
                    except Exception:
                        sess_count = 1
                    u['Sessions Completed'] = str(sess_count)
                    
                    try:
                        old_best = float(u.get('Best Combine Score', 0))
                    except Exception:
                        old_best = 0.0
                    new_score = float(session.get('combineScore', 0))
                    if new_score > old_best:
                        u['Best Combine Score'] = str(round(new_score))
                    break
            write_users_to_csv(users)

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({
                'success': True,
                'message': f"Session recorded to {filename} and updated in users.csv"
            }).encode('utf-8'))
            return

        self.send_error(404, "Endpoint not found")

class ThreadingApexServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

def run(port=PORT):
    server_address = ('', port)
    try:
        httpd = ThreadingApexServer(server_address, ApexHttpHandler)
        print(f"ApexCombine AI Server running on http://localhost:{port}/")
        print(f"Users CSV stored at: {USERS_CSV}")
        print(f"Individual Athlete CSVs stored in: {USERS_DIR}")
        print(f"Live Python AI Webcam stream: http://localhost:{port}/video_feed")
        httpd.serve_forever()
    except OSError as e:
        if port < 8010:
            print(f"Port {port} busy, trying port {port + 1}...")
            run(port + 1)
        else:
            raise e

if __name__ == '__main__':
    port = PORT
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run(port)

# ApexCombine AI — Sports Kinematics & Excel Telemetry Reports

An AI-powered mobile web platform that turns any smartphone camera into an Olympic-grade athletic assessment lab.

## Features
- **Universal Athletic Combine Drills**:
  - **Vertical Jump**: Flight time kinematics ($h = \frac{1}{2}gt^2$) and anaerobic peak power (Watts)
  - **Deep Squats**: Bilateral knee flexion, parallel depth, and knee valgus ACL risk tracking
  - **Push-Ups**: Horizontal plank rigidity, elbow flexion angle ($\le 90^\circ$ depth), rep pacing, and lockout
  - **Sprint Cadence**: Step frequency (SPM) and knee drive elevation angle
  - **5-10-5 Shuttle**: Lateral agility deceleration and change-of-direction timing
  - **Auto-Detect AI**: Continuous movement classifier detecting exercise signatures in real time
- **Interactive Telemetry Waveforms**: Real-time joint angle timeline and rep-by-rep work output bar charts
- **Athlete Login & CSV Records Storage**:
  - Secure athlete login and new user onboarding portal (`login.html`)
  - **Automatic Name Storage in CSV**: Every newly registered user's name, sport, ID, and timestamp are immediately appended to `data/users.csv`
  - **Personalized Athlete CSV Dossiers**: Generates individual athlete CSV files (`Athlete_<Name>_<ID>.csv`) tracking workout history, combine scores, and peak wattage
  - **1-Click Master CSV Export**: Download the live updated master users directory or personal dossiers directly from the UI

## Live Webcam & Real-Time Python AI Pose Detection

The system includes Python-powered computer vision pose estimation powered by **OpenCV** and **MediaPipe**:

- **Real-time Skeletal Landmark Tracking**: Tracks 33 3D bodily landmarks with millimeter accuracy.
- **Biomechanical Angle Protractor**: Live angle tracking (elbow flexion for push-ups, knee flexion for deep squats, hip extension for vertical jump).
- **Automated Drill Classification (Auto-Detect AI)**: Identifies whether the athlete is standing, jumping, squatting, or doing push-ups in real time.
- **Live Video Streaming to Web UI**: Streams processed frames via MJPEG `/video_feed` and real-time telemetry via `/api/camera/telemetry`.

### How to Run:

1. **Start the Python Web & Camera Server**:
   ```bash
   python server.py
   ```
   Open [http://localhost:8000](http://localhost:8000) and click **"Live Webcam (Python AI)"** to stream real-time pose tracking directly in the web browser!

2. **Run Standalone Desktop OpenCV Window**:
   ```bash
   python camera_detector.py
   ```
   Keyboard shortcuts in desktop window:
   - `[1]`: Vertical Jump
   - `[2]`: Deep Squat
   - `[3]`: Push-Ups
   - `[4]`: Sprint Cadence
   - `[A]`: Auto-Detect AI
   - `[C]`: Switch Camera (Index 0 / 1)
   - `[R]`: Reset Reps & Metrics
   - `[Q]`: Quit

3. **Diagnose Webcams on Your Machine**:
   ```bash
   python test_camera.py
   ```

## Running Locally

### Option 1: Python Built-In Local Server (Recommended for Live Webcam & CSV Writes)
Run the bundled Python server:
```bash
python server.py
```
Open [http://localhost:8000/login.html](http://localhost:8000/login.html) or [http://localhost:8000/index.html](http://localhost:8000/index.html) in your browser. All new user registrations will write directly to `data/users.csv` on your machine, and clicking **Live Webcam (Python AI)** will activate full hardware pose tracking!

### Option 2: Direct Browser / Static Hosting (Zero Setup)
Simply open `index.html` or `login.html` directly in any modern browser, or deploy to Netlify / GitHub Pages. The built-in client-side CSV engine synchronizes in browser storage and generates one-click downloadable CSV files.

## Deployment Instructions

### Option 1: Netlify Drop (Instant, Zero Setup)
1. Go to [https://app.netlify.com/drop](https://app.netlify.com/drop)
2. Drag and drop this entire project folder into your browser.
3. Your website will be live in 10 seconds with a free public URL!

### Option 2: GitHub Pages (Free Hosting)
1. Push this folder to a new GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
   git push -u origin main
   ```
2. In your repository on GitHub, go to **Settings > Pages**.
3. Under **Build and deployment > Branch**, select `main` and root `/`, then click **Save**.
4. Your site will be published at `https://<YOUR-USERNAME>.github.io/<YOUR-REPO-NAME>/`.

### Option 3: Vercel
1. Go to [https://vercel.com/new](https://vercel.com/new)
2. Import your GitHub repository and click **Deploy**.


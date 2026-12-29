#!/usr/bin/env python3
"""
ApexCombine AI - Standalone Live Python Webcam Pose & Kinematics App
Runs high-performance live camera pose tracking in a desktop OpenCV window.
"""

import cv2
import sys
import time
from pose_tracker import AthleticPoseTracker

def run_desktop_detector(cam_idx=0, initial_drill='auto_detect'):
    print("=====================================================")
    print("   APEXCOMBINE AI - LIVE PYTHON WEBCAM DETECTOR     ")
    print("=====================================================")
    print("Controls:")
    print("  [1] Vertical Jump")
    print("  [2] Deep Squat")
    print("  [3] Push-Ups")
    print("  [4] Sprint Cadence")
    print("  [A] Auto-Detect AI (Automatic Drill Classifier)")
    print("  [C] Switch Camera (Toggle Index 0 / 1)")
    print("  [R] Reset Reps & Metrics")
    print("  [Q] or [ESC] Quit")
    print("=====================================================\n")

    tracker = AthleticPoseTracker(preferred_cam=cam_idx)
    started = tracker.start_camera(cam_idx)
    
    if not started:
        print("[ERROR] Could not start physical webcam. Trying alternative index 1...")
        started = tracker.start_camera(1)
        if not started:
            print("[ERROR] No webcam could be opened. Please verify device permissions and close other apps.")
            return

    if initial_drill and initial_drill != 'auto_detect':
        tracker.set_drill(initial_drill)
        print(f"[DRILL] Initial drill set to: {initial_drill.replace('_', ' ').title()}")

    cv2.namedWindow("ApexCombine AI - Live Pose Kinematics", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ApexCombine AI - Live Pose Kinematics", 1280, 720)

    drill_keys = {
        ord('1'): 'vertical_jump',
        ord('2'): 'deep_squat',
        ord('3'): 'push_ups',
        ord('4'): 'sprint_cadence',
        ord('a'): 'auto_detect',
        ord('A'): 'auto_detect'
    }

    current_cam = tracker.preferred_cam

    try:
        while True:
            # Process single frame from camera with MediaPipe & kinematics
            res = tracker.process_next_frame(return_image=True)
            if isinstance(res, tuple):
                _, annotated = res
            else:
                continue

            h, w, _ = annotated.shape

            # Display footer controls hint
            footer_text = "Keys: [1] Jump | [2] Squat | [3] Push-Ups | [4] Cadence | [A] Auto-Detect | [C] Switch Cam | [R] Reset | [Q] Quit"
            cv2.rectangle(annotated, (0, h - 35), (w, h), (15, 12, 10), -1)
            cv2.putText(annotated, footer_text, (20, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow("ApexCombine AI - Live Pose Kinematics", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27: # ESC
                print("[INFO] Exiting Live Python Webcam.")
                break
            elif key in drill_keys:
                new_drill = drill_keys[key]
                tracker.set_drill(new_drill)
                print(f"[DRILL] Active drill set to: {new_drill}")
            elif key == ord('r') or key == ord('R'):
                tracker.rep_count = 0
                tracker.best_jump_inches = 0.0
                print("[RESET] Repetitions and telemetry reset.")
            elif key == ord('c') or key == ord('C'):
                tracker.stop_camera()
                current_cam = 1 if current_cam == 0 else 0
                tracker.start_camera(current_cam)
                print(f"[CAMERA] Switched to Camera Index {current_cam}.")

    finally:
        tracker.stop_camera()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    cam = 0
    initial_drill = 'auto_detect'
    drill_map = {
        '1': 'vertical_jump',
        '2': 'deep_squat',
        '3': 'push_ups',
        '4': 'sprint_cadence',
        'jump': 'vertical_jump',
        'squat': 'deep_squat',
        'pushup': 'push_ups',
        'cadence': 'sprint_cadence',
        'sprint': 'sprint_cadence',
        'auto': 'auto_detect'
    }

    for arg in sys.argv[1:]:
        arg_lower = arg.lower().strip()
        if arg_lower in drill_map:
            initial_drill = drill_map[arg_lower]
        elif arg_lower.isdigit() and int(arg_lower) in [0, 1, 2]:
            cam = int(arg_lower)

    run_desktop_detector(cam, initial_drill=initial_drill)

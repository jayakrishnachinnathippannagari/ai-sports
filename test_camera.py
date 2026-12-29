#!/usr/bin/env python3
"""
Test Camera Script
Checks available webcam indices, resolutions, and drivers.
"""
import cv2

def test_cameras():
    print("=== Scanning Available Webcams ===")
    available = []
    # Test up to index 4
    for idx in range(4):
        # Try DirectShow on Windows first for fast open
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # Try default backend
            cap = cv2.VideoCapture(idx)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"[OK] Camera index {idx}: Active ({w}x{h} @ {fps:.1f} FPS)")
                available.append(idx)
            else:
                print(f"[WARN] Camera index {idx}: Opened but returned empty frame (device may be busy).")
            cap.release()
        else:
            print(f"[INFO] Camera index {idx}: Not available.")
    
    if available:
        print(f"\nTotal functional webcams found: {len(available)} (Indices: {available})")
    else:
        print("\nNo active hardware webcams responded.")
    return available

if __name__ == '__main__':
    test_cameras()

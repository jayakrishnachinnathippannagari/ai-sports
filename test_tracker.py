#!/usr/bin/env python3
import sys, time
from pose_tracker import AthleticPoseTracker

def main():
    tracker = AthleticPoseTracker()
    if not tracker.start_camera():
        print('Failed to open camera')
        sys.exit(1)
    # capture a few frames
    for i in range(3):
        jpeg = tracker.process_next_frame(return_image=True)
        if jpeg:
            print('Frame', i, 'captured, size', len(jpeg))
        else:
            print('No frame captured')
        time.sleep(0.5)
    tracker.stop_camera()
    print('Done')

if __name__ == '__main__':
    main()

"""Record your real-occlusion test set with a webcam (Experiment 6).

    python capture_real.py

Hold the hand inside the green square while holding an object or partly
hidden, then press SPACE to save. Images go to data/real/<class>/.

Keys:
    0-9     choose the gesture class (number shown on screen)
    SPACE   save the current square
    q       quit

On a Mac, allow camera access for your terminal / VS Code when asked
(System Settings > Privacy & Security > Camera).
"""
import os
import time

import cv2

from common import CLASSES, REAL_DIR


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")
    current = 0
    counts = {c: len(os.listdir(os.path.join(REAL_DIR, c))) if os.path.isdir(os.path.join(REAL_DIR, c)) else 0
              for c in CLASSES}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror view, easier to use
        h, w = frame.shape[:2]
        side = int(min(h, w) * 0.6)
        x0, y0 = (w - side) // 2, (h - side) // 2
        view = frame.copy()
        cv2.rectangle(view, (x0, y0), (x0 + side, y0 + side), (0, 255, 0), 2)
        cv2.putText(view, f"class [{current}] {CLASSES[current]}  saved: {counts[CLASSES[current]]}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        legend = "  ".join(f"{i}:{c}" for i, c in enumerate(CLASSES))
        cv2.putText(view, legend, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow("capture (SPACE save, 0-9 class, q quit)", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("0") <= key <= ord("9") and key - ord("0") < len(CLASSES):
            current = key - ord("0")
        if key == ord(" "):
            crop = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (224, 224), interpolation=cv2.INTER_AREA)
            folder = os.path.join(REAL_DIR, CLASSES[current])
            os.makedirs(folder, exist_ok=True)
            cv2.imwrite(os.path.join(folder, f"{int(time.time() * 1000)}.jpg"), crop)
            counts[CLASSES[current]] += 1
    cap.release()
    cv2.destroyAllWindows()
    print("Saved per class:", counts)


if __name__ == "__main__":
    main()

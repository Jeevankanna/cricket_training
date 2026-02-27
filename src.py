import cv2

video_path = r"C:\Users\jeeva\OneDrive\Documents\cric_prj\videos\sample_vid.mp4"
cap = cv2.VideoCapture(video_path)
frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Show frame
    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Total frames:", frame_count)
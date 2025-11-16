import cv2
import mediapipe as mp
import numpy as np
import os
from scipy.signal import find_peaks

mp_pose = mp.solutions.pose

def draw_dashboard(frame, jump_count, hip_history, current_frame_idx, peaks):
    frame_height, frame_width, _ = frame.shape
    dash_height = 120
    dash_y_start = frame_height - dash_height
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, dash_y_start), (frame_width, frame_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    margin = 20
    title_width = 200
    count_width = 150
    title_x = margin
    cv2.putText(frame, "JUMP COUNTER", (title_x, dash_y_start + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    count_x_start = frame_width - count_width - margin
    cv2.putText(frame, f"{jump_count}", (count_x_start + 40, dash_y_start + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (40, 255, 120), 3, cv2.LINE_AA)
    graph_x_start = title_x + title_width + margin
    graph_width = max(100, frame_width - (title_width + count_width + (margin * 4)))
    graph_height = 80
    graph_y_start = dash_y_start + 20
    history_length = 200
    start_idx = max(0, current_frame_idx - history_length)
    end_idx = current_frame_idx
    graph_data = hip_history[start_idx:end_idx]
    if len(graph_data) > 1:
        min_val = min(graph_data) if graph_data else 0
        max_val = max(graph_data) if graph_data else 1
        range_val = max_val - min_val
        if range_val == 0: range_val = 1
        points = []
        for i, val in enumerate(graph_data):
            x = graph_x_start + int(i * graph_width / history_length)
            y = graph_y_start + graph_height - int((val - min_val) / range_val * graph_height)
            points.append((x, y))
        cv2.polylines(frame, [np.array(points)], isClosed=False, color=(255, 100, 0), thickness=2)
        for peak_idx in peaks:
            if start_idx <= peak_idx < end_idx:
                relative_idx = peak_idx - start_idx
                if relative_idx < len(points):
                    peak_x = points[relative_idx][0]
                    peak_y = points[relative_idx][1]
                    cv2.circle(frame, (peak_x, peak_y), 5, (0, 255, 255), -1)

def analyze_video_for_jumps(video_path, output_path):
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        return 0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    hip_positions = []
    min_jump_prominence = 10
    print("Phase 1: Analyzing hip movement...")
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)
            if results.pose_landmarks:
                left_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
                right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
                if left_hip.visibility > 0.5 and right_hip.visibility > 0.5:
                    avg_hip_y = (1 - (left_hip.y + right_hip.y) / 2) * height
                    hip_positions.append(avg_hip_y)
                else:
                    hip_positions.append(hip_positions[-1] if hip_positions else 0)
            else:
                hip_positions.append(hip_positions[-1] if hip_positions else 0)
    if not hip_positions:
        print("No pose detected in the video.")
        jump_count = 0
        peaks = []
    else:
        peaks, _ = find_peaks(hip_positions, prominence=min_jump_prominence)
        jump_count = len(peaks)
    print(f"Analysis complete. Total jumps detected: {jump_count}")
    print("Phase 2: Rendering annotated video...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        draw_dashboard(frame, jump_count, hip_positions, frame_idx, peaks)
        out.write(frame)
        frame_idx += 1
    cap.release()
    out.release()
    print(f"Annotated video saved to {output_path}")
    return jump_count

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Count jumps in a video using a peak detection algorithm.')
    parser.add_argument('--video', type=str, required=True, help='Path to the input video file.')
    parser.add_argument('--output', type=str, default='jump_count_video.mp4', help='Path to save the annotated video.')
    args = parser.parse_args()
    total_jumps = analyze_video_for_jumps(args.video, args.output)
    print(f"\nFinal jump count: {total_jumps}")

if __name__ == "__main__":
    main()

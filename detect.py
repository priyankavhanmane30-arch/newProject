#!/usr/bin/env python3
"""
Standalone Python AI detection script
Accepts file path as argument and outputs JSON analysis results
"""
import os
import sys
import json
import tempfile
import traceback
import cv2
import numpy as np

# Global fallback flags
DEEPFACE_AVAILABLE = False
MEDIAPIPE_AVAILABLE = False

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    pass

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except (ImportError, AttributeError):
    pass


def is_video_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.flv', '.wmv'}


def is_image_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def sample_frames(filepath: str, max_frames: int = 8):
    """Extract frames from video or image"""
    if is_video_file(filepath):
        cap = cv2.VideoCapture(filepath)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return frames

        step = max(1, total_frames // max_frames)
        current = 0
        while len(frames) < max_frames and cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_FRAMES, current)
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            current += step
        cap.release()
        return frames

    image = cv2.imread(filepath)
    return [image] if image is not None else []


def extract_face_roi(frame: np.ndarray):
    """Extract face region of interest"""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    return frame[y:y + h, x:x + w], (x, y, w, h)


def local_binary_pattern(gray_image: np.ndarray) -> np.ndarray:
    """Compute local binary pattern"""
    h, w = gray_image.shape[:2]
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            center = gray_image[y, x]
            block = gray_image[y - 1:y + 2, x - 1:x + 2]
            binary = (block >= center).astype(np.uint8)
            binary[1, 1] = 0
            lbp[y - 1, x - 1] = (binary[0, 0] << 7) | (binary[0, 1] << 6) | (binary[0, 2] << 5) | (binary[1, 2] << 4) | (binary[2, 2] << 3) | (binary[2, 1] << 2) | (binary[2, 0] << 1) | binary[1, 0]
    return lbp


def analyze_skin_texture(frames):
    """Skin Sensor: Texture Analysis using Laplacian variance"""
    skin_scores = []
    for frame in frames:
        if frame is None:
            continue
        face, _ = extract_face_roi(frame)
        if face is None:
            continue

        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(face_gray, cv2.CV_64F)
        blur_variance = float(np.var(lap))

        lbp = local_binary_pattern(face_gray)
        lbp_hist = np.bincount(lbp.ravel(), minlength=256).astype(np.float32)
        lbp_hist /= (np.sum(lbp_hist) + 1e-8)
        lbp_entropy = -np.sum(lbp_hist * np.log(lbp_hist + 1e-8))
        lbp_score = np.clip(lbp_entropy / 5.0, 0.0, 1.0)

        lap_score = np.clip(blur_variance / 1400.0, 0.0, 1.0)
        texture_score = float(0.55 * lap_score + 0.45 * lbp_score)
        skin_scores.append(texture_score)

    if not skin_scores:
        return 0.45

    return float(np.mean(skin_scores))


def analyze_face_consistency(frames):
    """Face Recognition: DeepFace embeddings and landmark consistency"""
    if not MEDIAPIPE_AVAILABLE:
        return 0.55

    try:
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
    except (ImportError, AttributeError):
        return 0.55

    embeddings = []
    ratios = []

    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5) as face_mesh:
        for frame in frames:
            if frame is None:
                continue

            face, _ = extract_face_roi(frame)
            if face is None:
                continue

            if DEEPFACE_AVAILABLE:
                try:
                    representation = DeepFace.represent(
                        face,
                        model_name='Facenet512',
                        enforce_detection=False,
                        detector_backend='opencv'
                    )
                    embedding = np.asarray(representation, dtype=np.float32).flatten()
                    if embedding.size > 0:
                        embeddings.append(embedding)
                except Exception:
                    pass

            rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                continue

            landmarks = result.multi_face_landmarks[0].landmark
            landmarks_arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

            if landmarks_arr.shape[0] < 468:
                continue

            left_eye = np.mean(landmarks_arr[[33, 133]], axis=0)
            right_eye = np.mean(landmarks_arr[[362, 263]], axis=0)
            nose_tip = landmarks_arr[1]
            mouth_center = np.mean(landmarks_arr[[0, 17, 84, 314]], axis=0)

            eye_dist = np.linalg.norm(left_eye - right_eye)
            nose_eye_dist = np.linalg.norm(nose_tip - (left_eye + right_eye) / 2.0)
            mouth_nose_dist = np.linalg.norm(mouth_center - nose_tip)

            if eye_dist > 1e-6:
                ratios.append([
                    nose_eye_dist / eye_dist,
                    mouth_nose_dist / eye_dist
                ])

    if not embeddings and not ratios:
        return 0.4

    similarity_score = 0.75
    if len(embeddings) > 1:
        diffs = [np.linalg.norm(embeddings[i] - embeddings[i - 1]) for i in range(1, len(embeddings))]
        similarity_score = 1.0 - np.clip(float(np.mean(diffs)) / 32.0, 0.0, 1.0)

    landmark_score = 0.75
    if len(ratios) > 1:
        deltas = np.std(np.array(ratios), axis=0)
        landmark_score = 1.0 - np.clip(np.mean(deltas) / 0.08, 0.0, 1.0)

    return float(0.55 * similarity_score + 0.45 * landmark_score)


def analyze_body_language(frames):
    """Body Language: MediaPipe Pose analysis for unnatural movements"""
    if not MEDIAPIPE_AVAILABLE:
        return 0.55

    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
    except (ImportError, AttributeError):
        return 0.55

    head_angles = []
    torso_angles = []
    head_movements = []
    torso_movements = []
    last_head = None
    last_torso = None

    with mp_pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        for frame in frames:
            if frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(rgb)
            if not pose_results.pose_landmarks:
                continue

            landmarks = pose_results.pose_landmarks.landmark
            left_shoulder = np.array([landmarks[11].x, landmarks[11].y], dtype=np.float32)
            right_shoulder = np.array([landmarks[12].x, landmarks[12].y], dtype=np.float32)
            nose = np.array([landmarks[0].x, landmarks[0].y], dtype=np.float32)
            left_hip = np.array([landmarks[23].x, landmarks[23].y], dtype=np.float32)
            right_hip = np.array([landmarks[24].x, landmarks[24].y], dtype=np.float32)

            shoulder_center = (left_shoulder + right_shoulder) / 2.0
            hip_center = (left_hip + right_hip) / 2.0
            head_vec = nose - shoulder_center
            torso_vec = hip_center - shoulder_center

            head_angle = float(np.arctan2(head_vec[1], head_vec[0]))
            torso_angle = float(np.arctan2(torso_vec[1], torso_vec[0]))
            head_angles.append(head_angle)
            torso_angles.append(torso_angle)

            if last_head is not None:
                head_movements.append(np.linalg.norm(head_vec - last_head))
            if last_torso is not None:
                torso_movements.append(np.linalg.norm(torso_vec - last_torso))

            last_head = head_vec
            last_torso = torso_vec

    if not head_angles or not torso_angles:
        return 0.55

    head_motion = float(np.mean(head_movements)) if head_movements else 0.0
    torso_motion = float(np.mean(torso_movements)) if torso_movements else 0.0
    angle_sync = 1.0 - np.clip(abs(np.mean(head_angles) - np.mean(torso_angles)) / 1.2, 0.0, 1.0)

    if head_motion > 0.02 and torso_motion < 0.01:
        sync_penalty = 0.4
    else:
        sync_penalty = 1.0

    body_score = float(np.clip(0.6 * angle_sync + 0.4 * min(1.0, torso_motion / 0.04) * sync_penalty, 0.0, 1.0))
    return body_score


def perform_comprehensive_analysis(file_path):
    """Run all three analysis modules"""
    frames = sample_frames(file_path, max_frames=8)
    if not frames:
        return 0.5, 0.5, 0.5

    skin_score = analyze_skin_texture(frames)
    face_score = analyze_face_consistency(frames)
    body_score = analyze_body_language(frames)
    return skin_score, face_score, body_score


def main():
    """Main entry point - expects file path as command line argument"""
    if len(sys.argv) < 2:
        result = {
            'error': 'No file path provided',
            'skin_score': 0.5,
            'face_score': 0.5,
            'body_score': 0.5,
            'average_score': 0.5,
            'final_result': 'UNKNOWN'
        }
        print(json.dumps(result))
        sys.exit(1)

    file_path = sys.argv[1]

    if not os.path.exists(file_path):
        result = {
            'error': f'File not found: {file_path}',
            'skin_score': 0.5,
            'face_score': 0.5,
            'body_score': 0.5,
            'average_score': 0.5,
            'final_result': 'UNKNOWN'
        }
        print(json.dumps(result))
        sys.exit(1)

    try:
        skin_score, face_score, body_score = perform_comprehensive_analysis(file_path)
        average = (skin_score + face_score + body_score) / 3
        final_result = 'REAL' if average > 0.7 else 'FAKE'

        # Determine individual results
        skin_result = 'Real' if skin_score > 0.5 else 'Fake'
        face_result = 'Real' if face_score > 0.5 else 'Fake'
        body_result = 'Real' if body_score > 0.5 else 'Fake'

        result = {
            'error': None,
            'skin_score': round(skin_score, 4),
            'face_score': round(face_score, 4),
            'body_score': round(body_score, 4),
            'skin_result': skin_result,
            'face_result': face_result,
            'body_result': body_result,
            'average_score': round(average, 4),
            'final_result': final_result
        }
        print(json.dumps(result))
        sys.exit(0)

    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        result = {
            'error': str(e),
            'skin_score': 0.5,
            'face_score': 0.5,
            'body_score': 0.5,
            'average_score': 0.5,
            'final_result': 'ERROR'
        }
        print(json.dumps(result))
        sys.exit(1)


if __name__ == '__main__':
    main()

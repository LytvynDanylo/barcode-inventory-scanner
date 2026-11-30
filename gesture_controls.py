def classify_gesture(hand_landmarks, handedness):
    points = hand_landmarks.landmark
    hand_side = str(handedness).upper()
    if hand_side not in ("LEFT", "RIGHT"):
        return "UNKNOWN"

    other_fingers_curled = all(
        points[tip].y > points[pip].y
        for tip, pip in ((12, 10), (16, 14), (20, 18))
    )
    index_up = (
        points[8].y < points[6].y < points[5].y
        and other_fingers_curled
    )
    if index_up:
        return f"{hand_side}_INDEX"

    index_curled = points[8].y > points[6].y
    thumb_up = (
        points[4].y < points[3].y < points[2].y
        and index_curled
        and other_fingers_curled
    )
    if thumb_up:
        return f"{hand_side}_THUMB"
    return "UNKNOWN"

class GestureDebouncer:
    """Require a stable gesture and emit it only once until the hand is released."""

    def __init__(self, required_frames=10):
        self.required_frames = required_frames
        self.candidate = "UNKNOWN"
        self.frames = 0
        self.latched = "UNKNOWN"

    def reset(self):
        self.candidate = "UNKNOWN"
        self.frames = 0
        self.latched = "UNKNOWN"

    def update(self, gesture):
        if gesture == self.candidate:
            self.frames += 1
        else:
            self.candidate = gesture
            self.frames = 1

        if self.frames < self.required_frames:
            return None
        if gesture == "UNKNOWN":
            self.latched = "UNKNOWN"
            return None
        if gesture == self.latched:
            return None
        self.latched = gesture
        return gesture

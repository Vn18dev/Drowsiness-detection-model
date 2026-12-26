"""Project-wide constants: colors, thresholds, labels, and GUI defaults."""

from pathlib import Path

# Root directory of the Drowsiness Detection project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Labels
LABEL_SLEEPING = "Sleeping"
LABEL_AWAKE = "Awake"
DROWSINESS_CLASSES = [LABEL_AWAKE, LABEL_SLEEPING]

# BGR Colors for OpenCV drawing
COLOR_SLEEPING_BGR = (0, 0, 255)      # Red for sleeping people
COLOR_AWAKE_BGR = (0, 200, 0)         # Green for awake people
COLOR_FACE_BGR = (255, 180, 0)        # Cyan/Blue for face box
COLOR_EYE_BGR = (255, 255, 0)         # Yellow for eye box
COLOR_TEXT_BG_DARK = (20, 20, 20)
COLOR_WHITE = (255, 255, 255)

# Hex Colors for Tkinter GUI
GUI_BG_DARK = "#12151C"
GUI_BG_PANEL = "#1B202B"
GUI_BG_CARD = "#232938"
GUI_FG_PRIMARY = "#F3F5F9"
GUI_FG_MUTED = "#9AA4B8"
GUI_ACCENT_BLUE = "#3B82F6"
GUI_ACCENT_RED = "#EF4444"
GUI_ACCENT_GREEN = "#22C55E"
GUI_ACCENT_AMBER = "#F59E0B"
GUI_BORDER = "#2E3648"

# Detection thresholds
DEFAULT_PERSON_CONF = 0.40
DEFAULT_SLEEP_THRESHOLD = 0.50
DEFAULT_ALERT_COOLDOWN_SEC = 5.0

# Image / tensor defaults
DROWSINESS_INPUT_SIZE = (128, 128)
AGE_INPUT_SIZE = (128, 128)
MIN_AGE = 1
MAX_AGE = 95

# Age brackets for formatted display
AGE_BRACKETS = [
    (0, 12, "Child"),
    (13, 19, "Teen"),
    (20, 35, "Young Adult"),
    (36, 55, "Adult"),
    (56, 120, "Senior"),
]

"""LASA-Firewall package."""
import os as _os

# PyTorch only: stop transformers importing TensorFlow (on Kaggle it prints
# misleading "Could not find cuda drivers" lines and slows start-up).
_os.environ.setdefault("USE_TF", "0")
_os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

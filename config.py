import os
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

# MySQL Database configuration
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "smart_attendance")

# Recognition default threshold (cosine similarity)
RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.6"))
# How many positive detections required before confirming attendance (reduces false positives)
RECOGNITION_CONFIRMATIONS = int(os.getenv("RECOGNITION_CONFIRMATIONS", "2"))
# Automatic retrain settings
AUTO_RETRAIN_PHOTOS = int(os.getenv("AUTO_RETRAIN_PHOTOS", "3"))  # retrain after this many photos per person
AUTO_APPLY_SUGGESTED_THRESHOLD = os.getenv("AUTO_APPLY_SUGGESTED_THRESHOLD", "true").lower() in ("1","true","yes")

# Twilio SMS API configuration
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER")
TWILIO_TO_NUMBER = os.getenv("TWILIO_TO_NUMBER")

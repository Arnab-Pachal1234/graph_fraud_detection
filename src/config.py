import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    NEO4J_URI = os.getenv("NEO4J_URI")
    NEO4J_USER = os.getenv("NEO4J_USER")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
   
    HIDDEN_CHANNELS = int(os.getenv("HIDDEN_CHANNELS", 64))
    LR = float(os.getenv("LEARNING_RATE", 0.01))
    EPOCHS = int(os.getenv("EPOCHS", 100))
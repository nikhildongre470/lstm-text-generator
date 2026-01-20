import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.preprocess import download_dataset, load_and_clean_text, create_sequences, prepare_data
from src.model import create_model
from src.train import generate_text

if __name__ == "__main__":
    # Settings
    DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    DATA_PATH = "data/shakespeare.txt"
    OUTPUT_FILE = "generated_samples.txt"
    MODEL_DIR = "models"
    SEQ_LENGTH = 50 + 1
    
    if not os.path.exists('data'):
        os.makedirs('data')
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 1. Load Data
    if not os.path.exists(DATA_PATH):
        download_dataset(DATA_URL, DATA_PATH)

    tokens = load_and_clean_text(DATA_PATH)
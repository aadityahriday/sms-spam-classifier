import pandas as pd
import os
from typing import Tuple
from src.logger import get_logger

logger = get_logger(__name__)

class DataIngestion:
    """Handles loading and validating the raw dataset."""
    
    def __init__(self, data_path: str):
        self.data_path = data_path

    def load_data(self) -> pd.DataFrame:
        """
        Loads the dataset from the specified path.
        Returns a DataFrame with 'label' and 'text' columns.
        """
        logger.info(f"Loading data from {self.data_path}")
        if not os.path.exists(self.data_path):
            logger.error(f"Data file not found at {self.data_path}")
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
            
        try:
            df = pd.read_csv(self.data_path, encoding='latin-1')
            df = df.iloc[:, :2]
            df.columns = ['label', 'text']
            df['label'] = df['label'].map({'ham': 0, 'spam': 1})
            
            # Drop missing values if any
            df.dropna(inplace=True)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise e

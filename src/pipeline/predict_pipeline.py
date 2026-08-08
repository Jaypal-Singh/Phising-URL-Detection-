import os
import sys
import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer

from src.logging.logger import logging
from src.exceptions.exception import CustomException
from src.utils.main_utils.utils import load_object
from src.components.data_transformation import DataTransformation
from src.components.model import BERTLSTMFusionClassifier

class PredictionPipeline:
    def __init__(self):
        try:
            self.model_path = os.path.join("models", "model.pth")
            self.preprocessor_path = os.path.join("models", "preprocessor.pkl")
            
            logging.info("Loading PyTorch model checkpoint and tabular preprocessor")
            
            # Load preprocessor
            self.preprocessor = load_object(self.preprocessor_path)
            
            # Load PyTorch checkpoint
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logging.info(f"Prediction compute device: {self.device}")
            
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Reconstruct model from checkpoint parameters
            self.model = BERTLSTMFusionClassifier(
                tabular_dim=checkpoint['tabular_dim'],
                lstm_hidden_size=checkpoint['lstm_hidden_size'],
                lstm_layers=checkpoint['lstm_layers'],
                freeze_bert=checkpoint['freeze_bert']
            )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            # Load tokenizer
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            logging.info("PyTorch BERT-LSTM Fusion model loaded successfully for prediction")
        except Exception as e:
            raise CustomException(e, sys)

    def predict(self, urls: list) -> list:
        """Takes a list of raw URL strings and returns predictions (0 = legitimate, 1 = phishing)."""
        try:
            logging.info(f"Initiating sequence-fusion prediction for {len(urls)} URLs")
            
            # Create a dataframe
            df = pd.DataFrame({"url": urls})
            
            # 1. Extract lexical features
            transformer = DataTransformation(None, None)
            df_lexical = transformer.extract_lexical_features(df)
            
            # 2. Extract anomaly detection features
            df_anomaly = self.preprocessor.transform(df_lexical)
            
            # Combine features
            df_transformed = pd.concat([df_lexical, df_anomaly], axis=1)
            
            # Drop helper string columns to match trainer features exactly
            cols_to_drop = ['url', 'hostname', 'path']
            df_final = df_transformed.drop(columns=cols_to_drop)
            
            # Standard prediction features array
            X = df_final.values.astype(np.float32)
            
            # 3. Tokenize URLs for BERT
            encodings = self.tokenizer(
                urls,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            tabular_features = torch.tensor(X, dtype=torch.float).to(self.device)
            
            # 4. Predict
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask, tabular_features)
                probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                # Handle single-element predictions
                if probs.ndim == 0:
                    probs = np.array([probs])
                preds = (probs > 0.5).astype(int)
            
            results = []
            for url, pred, prob in zip(urls, preds, probs):
                results.append({
                    "url": url,
                    "prediction": int(pred),
                    "phishing_probability": float(prob),
                    "classification": "Phishing" if pred == 1 else "Legitimate"
                })
            
            return results
        except Exception as e:
            raise CustomException(e, sys)

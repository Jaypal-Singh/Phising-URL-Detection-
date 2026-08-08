import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow
import mlflow.pytorch

from src.logging.logger import logging
from src.exceptions.exception import CustomException
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from src.components.model import BERTLSTMFusionClassifier
from src.utils.main_utils.utils import load_object, save_object

class URLDataset(Dataset):
    """Custom Dataset for URLs tokenization and tabular features handling."""
    def __init__(self, urls, tabular_features, labels, tokenizer, max_length=128):
        self.urls = urls
        self.tabular_features = tabular_features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, idx):
        url = str(self.urls[idx])
        tab_feat = self.tabular_features[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            url,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'tabular_features': torch.tensor(tab_feat, dtype=torch.float),
            'label': torch.tensor(label, dtype=torch.float)
        }

class ModelTrainer:
    def __init__(self, model_trainer_config: ModelTrainerConfig, data_transformation_artifact: DataTransformationArtifact):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        logging.info("Initiating Model Trainer component for PyTorch BERT-LSTM Fusion model with MLflow tracking")
        try:
            # 1. Load transformed train and test datasets
            train_arr = np.load(self.data_transformation_artifact.transformed_train_file_path)
            test_arr = np.load(self.data_transformation_artifact.transformed_test_file_path)

            # Load matching raw URL string files
            transformed_dir = os.path.dirname(self.data_transformation_artifact.transformed_train_file_path)
            train_urls_df = pd.read_csv(os.path.join(transformed_dir, "train_urls.csv"))
            test_urls_df = pd.read_csv(os.path.join(transformed_dir, "test_urls.csv"))

            train_urls = train_urls_df['url'].values
            test_urls = test_urls_df['url'].values

            # Split features and labels
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            # 2. Cap datasets to make CPU training execution feasible if config is set
            max_samples = self.model_trainer_config.max_training_samples
            if max_samples is not None:
                logging.info(f"Capping training and testing datasets to {max_samples} samples for CPU feasibility")
                train_idx = min(max_samples, len(X_train))
                test_idx = min(max_samples // 4, len(X_test)) # Use 25% of cap for test validation
                
                X_train, y_train, train_urls = X_train[:train_idx], y_train[:train_idx], train_urls[:train_idx]
                X_test, y_test, test_urls = X_test[:test_idx], y_test[:test_idx], test_urls[:test_idx]

            logging.info(f"Training set: {len(train_urls)} samples, Test set: {len(test_urls)} samples")

            # 3. Setup Tokenizer & Datasets
            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            
            train_dataset = URLDataset(train_urls, X_train, y_train, tokenizer, self.model_trainer_config.max_length)
            test_dataset = URLDataset(test_urls, X_test, y_test, tokenizer, self.model_trainer_config.max_length)

            train_loader = DataLoader(train_dataset, batch_size=self.model_trainer_config.batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=self.model_trainer_config.batch_size, shuffle=False)

            # 4. Instantiate Model
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logging.info(f"Using compute device: {device}")

            tabular_dim = X_train.shape[1]
            logging.info(f"Tabular features dimension size: {tabular_dim}")

            model = BERTLSTMFusionClassifier(
                tabular_dim=tabular_dim,
                lstm_hidden_size=64,
                lstm_layers=1,
                freeze_bert=self.model_trainer_config.freeze_bert
            ).to(device)

            # 5. Loss & Optimizer
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=self.model_trainer_config.learning_rate)

            # 6. MLflow Tracking and Training Loop
            mlflow.set_experiment("Phishing_URL_Detection")
            
            with mlflow.start_run():
                # Log model parameters
                mlflow.log_param("epochs", self.model_trainer_config.epochs)
                mlflow.log_param("batch_size", self.model_trainer_config.batch_size)
                mlflow.log_param("learning_rate", self.model_trainer_config.learning_rate)
                mlflow.log_param("max_length", self.model_trainer_config.max_length)
                mlflow.log_param("freeze_bert", self.model_trainer_config.freeze_bert)
                mlflow.log_param("max_training_samples", self.model_trainer_config.max_training_samples)
                mlflow.log_param("tabular_dim", tabular_dim)
                mlflow.log_param("device", str(device))

                epochs = self.model_trainer_config.epochs
                logging.info(f"Starting BERT-LSTM Fusion Model training for {epochs} epochs...")
                
                for epoch in range(epochs):
                    model.train()
                    epoch_loss = 0.0
                    
                    for step, batch in enumerate(train_loader):
                        input_ids = batch['input_ids'].to(device)
                        attention_mask = batch['attention_mask'].to(device)
                        tabular_features = batch['tabular_features'].to(device)
                        labels = batch['label'].to(device).unsqueeze(1)

                        optimizer.zero_grad()
                        
                        logits = model(input_ids, attention_mask, tabular_features)
                        loss = criterion(logits, labels)
                        
                        loss.backward()
                        optimizer.step()
                        
                        epoch_loss += loss.item()
                        
                        if (step + 1) % 50 == 0:
                            logging.info(f"  Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | Batch Loss: {loss.item():.4f}")

                    avg_loss = epoch_loss / len(train_loader)
                    logging.info(f"Epoch {epoch+1}/{epochs} Completed. Average Training Loss: {avg_loss:.6f}")
                    mlflow.log_metric("epoch_train_loss", avg_loss, step=epoch)

                logging.info("Training complete. Starting Model Evaluation stage")

                # 7. Model Evaluation on Test set
                model.eval()
                all_preds = []
                all_probs = []
                all_targets = []

                with torch.no_grad():
                    for batch in test_loader:
                        input_ids = batch['input_ids'].to(device)
                        attention_mask = batch['attention_mask'].to(device)
                        tabular_features = batch['tabular_features'].to(device)
                        labels = batch['label'].to(device)

                        logits = model(input_ids, attention_mask, tabular_features)
                        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                        preds = (probs > 0.5).astype(int)

                        all_probs.extend(probs)
                        all_preds.extend(preds)
                        all_targets.extend(labels.cpu().numpy())

                accuracy = accuracy_score(all_targets, all_preds)
                precision = precision_score(all_targets, all_preds)
                recall = recall_score(all_targets, all_preds)
                f1 = f1_score(all_targets, all_preds)
                auc = roc_auc_score(all_targets, all_probs)

                metrics = {
                    "accuracy": float(accuracy),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1_score": float(f1),
                    "roc_auc": float(auc)
                }

                logging.info(f"Evaluation metrics of Trained Fusion model: {metrics}")

                # Log final test evaluation metrics to MLflow
                mlflow.log_metrics(metrics)

                # Log model architecture artifact
                try:
                    mlflow.pytorch.log_model(model, artifact_path="bert_lstm_fusion_model", serialization_format="pickle")
                    logging.info("Logged PyTorch model to MLflow registry")
                except Exception as mlflow_err:
                    logging.warning(f"Could not log PyTorch model to MLflow: {mlflow_err}")

            if accuracy < self.model_trainer_config.expected_accuracy:
                raise Exception(f"Model accuracy ({accuracy:.4f}) is lower than the expected accuracy threshold ({self.model_trainer_config.expected_accuracy:.4f})")

            # 8. Save Model State & Configuration Parameters
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'tabular_dim': tabular_dim,
                'lstm_hidden_size': 64,
                'lstm_layers': 1,
                'freeze_bert': self.model_trainer_config.freeze_bert
            }

            # Save PyTorch checkpoint to artifacts directory (.pth format)
            os.makedirs(os.path.dirname(self.model_trainer_config.trained_model_file_path), exist_ok=True)
            torch.save(checkpoint, self.model_trainer_config.trained_model_file_path)
            logging.info(f"Saved PyTorch checkpoint to artifacts: {self.model_trainer_config.trained_model_file_path}")

            # Save to main models directory as model.pth
            main_model_path = os.path.join(self.model_trainer_config.model_dir, "model.pth")
            os.makedirs(os.path.dirname(main_model_path), exist_ok=True)
            torch.save(checkpoint, main_model_path)
            logging.info(f"Saved PyTorch checkpoint to main models directory: {main_model_path}")

            # Copy preprocessor to main models directory as well
            preprocessor = load_object(self.data_transformation_artifact.transformed_object_file_path)
            main_preprocessor_path = os.path.join(self.model_trainer_config.model_dir, "preprocessor.pkl")
            save_object(main_preprocessor_path, preprocessor)
            logging.info(f"Saved preprocessor to main models directory: {main_preprocessor_path}")

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metrics
            )
            return model_trainer_artifact

        except Exception as e:
            raise CustomException(e, sys)

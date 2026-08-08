import os
import sys
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.logging.logger import logging
from src.exceptions.exception import CustomException
from src.entity.config_entity import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact

class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
            raise CustomException(e, sys)

    def _is_valid_url_pattern(self, url):
        return bool(re.match(r'^https?://', str(url)))

    def import_data_from_raw(self) -> pd.DataFrame:
        """Reads raw data files from data/raw, cleans, balances, and merges them."""
        try:
            logging.info("Importing raw data from files")
            
            # Check if preprocessed clean dataset exists in preprocessed_data or data directory
            for clean_path in [
                os.path.join("data", "preprocessed_data", "clean_data.csv"),
                os.path.join("data", "clean_data.csv")
            ]:
                if os.path.exists(clean_path):
                    logging.info(f"Found preprocessed dataset at {clean_path}. Loading directly.")
                    df_clean = pd.read_csv(clean_path)
                    if 'url' in df_clean.columns and 'label' in df_clean.columns and len(df_clean) > 0:
                        return df_clean

            raw_dir = self.data_ingestion_config.raw_data_dir
            
            # 1. URLhaus
            urlhaus_csv = os.path.join(raw_dir, 'URLhaus.csv')
            urlhaus_txt = os.path.join(raw_dir, 'URLhaus.txt')
            urlhaus_cols = ['id', 'dateadded', 'url', 'url_status', 'last_online', 'threat', 'tags', 'urlhaus_link', 'reporter']
            
            df_urlhaus_list = []
            if os.path.exists(urlhaus_csv):
                logging.info(f"Reading {urlhaus_csv}")
                df_urlhaus1 = pd.read_csv(urlhaus_csv, comment='#', names=urlhaus_cols)
                df_urlhaus_list.append(df_urlhaus1)
            if os.path.exists(urlhaus_txt):
                logging.info(f"Reading {urlhaus_txt}")
                df_urlhaus2 = pd.read_csv(urlhaus_txt, comment='#', names=urlhaus_cols)
                df_urlhaus_list.append(df_urlhaus2)
                
            if len(df_urlhaus_list) > 0:
                df_urlhaus = pd.concat(df_urlhaus_list).drop_duplicates()
                urls_urlhaus = df_urlhaus['url'].dropna().astype(str)
            else:
                logging.warning("No URLhaus files found in raw data directory.")
                urls_urlhaus = pd.Series([], dtype=str)

            # 2. PhishTank
            phishtank_csv = os.path.join(raw_dir, 'PhishTank.csv')
            if os.path.exists(phishtank_csv):
                logging.info(f"Reading {phishtank_csv}")
                df_phishtank = pd.read_csv(phishtank_csv)
                urls_phishtank = df_phishtank['url'].dropna().astype(str)
            else:
                logging.warning("No PhishTank.csv file found in raw data directory.")
                urls_phishtank = pd.Series([], dtype=str)

            # Combine phishing URLs
            combined_phishing_urls = pd.concat([urls_urlhaus, urls_phishtank]).drop_duplicates().reset_index(drop=True)
            num_phishing = len(combined_phishing_urls)
            logging.info(f"Total unique phishing URLs (label 1): {num_phishing}")

            df_phishing = pd.DataFrame({
                'url': combined_phishing_urls,
                'label': 1
            })

            # 3. Tranco (legitimate domains)
            tranco_csv = os.path.join(raw_dir, 'Tranco Top 1M.csv')
            if os.path.exists(tranco_csv):
                logging.info(f"Reading {tranco_csv}")
                df_tranco = pd.read_csv(tranco_csv, names=['rank', 'domain'])
                
                # Sample domains to match phishing counts (or take all if too small)
                n_samples = min(num_phishing, len(df_tranco))
                df_tranco_sampled = df_tranco.sample(n=n_samples, random_state=42).copy()
                df_tranco_sampled['url'] = 'https://' + df_tranco_sampled['domain'].astype(str)
                
                df_legitimate = pd.DataFrame({
                    'url': df_tranco_sampled['url'],
                    'label': 0
                })
                logging.info(f"Generated legitimate URLs (label 0): {len(df_legitimate)}")
            else:
                logging.warning("No Tranco Top 1M.csv file found. Legitimate class will be empty.")
                df_legitimate = pd.DataFrame({'url': [], 'label': []})

            # Merge legitimate and phishing datasets
            df_merged = pd.concat([df_legitimate, df_phishing], ignore_index=True)
            df_merged = df_merged.dropna(subset=['url'])
            df_merged['url'] = df_merged['url'].str.strip()
            
            # Clean invalid URLs (must start with http:// or https://)
            df_cleaned = df_merged[df_merged['url'].apply(self._is_valid_url_pattern)].copy()
            df_cleaned = df_cleaned.sample(frac=1, random_state=42).reset_index(drop=True)
            logging.info(f"Final combined cleaned dataset shape: {df_cleaned.shape}")
            
            return df_cleaned
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        logging.info("Initiating Data Ingestion component")
        try:
            # Check if we can read directly from preprocessed/clean_data.csv to save processing time
            # if the raw data processing is too slow. But let's build the proper ingestion.
            feature_store_path = self.data_ingestion_config.feature_store_file_path
            os.makedirs(os.path.dirname(feature_store_path), exist_ok=True)

            # Build feature store dataset
            df = self.import_data_from_raw()
            
            # Save to feature store
            df.to_csv(feature_store_path, index=False)
            logging.info(f"Saved dataset to feature store: {feature_store_path}")

            # Train test split
            logging.info("Performing train test split")
            train_set, test_set = train_test_split(
                df, 
                test_size=self.data_ingestion_config.train_test_split_ratio, 
                random_state=42,
                stratify=df['label']
            )

            # Create ingested directories
            os.makedirs(os.path.dirname(self.data_ingestion_config.train_file_path), exist_ok=True)
            os.makedirs(os.path.dirname(self.data_ingestion_config.test_file_path), exist_ok=True)

            # Save train and test csv
            train_set.to_csv(self.data_ingestion_config.train_file_path, index=False)
            test_set.to_csv(self.data_ingestion_config.test_file_path, index=False)
            logging.info("Ingested train and test files saved successfully")

            data_ingestion_artifact = DataIngestionArtifact(
                train_file_path=self.data_ingestion_config.train_file_path,
                test_file_path=self.data_ingestion_config.test_file_path
            )
            return data_ingestion_artifact

        except Exception as e:
            raise CustomException(e, sys)

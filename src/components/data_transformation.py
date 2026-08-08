import os
import sys
import html
import math
import re
import pandas as pd
import numpy as np
from urllib.parse import urlparse
from collections import Counter

from src.logging.logger import logging
from src.exceptions.exception import CustomException
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataValidationArtifact, DataTransformationArtifact
from src.components.anomaly_detection import AnomalyFeatureGenerator
from src.utils.main_utils.utils import save_numpy_array_data, save_object

class DataTransformation:
    def __init__(self, data_transformation_config: DataTransformationConfig, data_validation_artifact: DataValidationArtifact):
        try:
            self.data_transformation_config = data_transformation_config
            self.data_validation_artifact = data_validation_artifact
        except Exception as e:
            raise CustomException(e, sys)

    @staticmethod
    def get_hostname(url):
        try:
            return urlparse(url).netloc
        except:
            return ''

    @staticmethod
    def get_path(url):
        try:
            return urlparse(url).path
        except:
            return ''

    @staticmethod
    def has_ip(hostname):
        pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        return 1 if re.match(pattern, hostname.split(':')[0]) else 0

    @staticmethod
    def has_double_slash_redirect(url):
        pos = url.find('//', 8)  # skip past http:// or https://
        return 1 if pos != -1 else 0

    @staticmethod
    def count_suspicious_words(url):
        suspicious_words = ['login', 'signin', 'verify', 'update', 'secure', 'account',
                            'banking', 'confirm', 'password', 'ebayisapi', 'webscr']
        url_lower = url.lower()
        return sum(word in url_lower for word in suspicious_words)

    @staticmethod
    def calculate_entropy(text):
        if len(text) == 0:
            return 0
        counts = Counter(text)
        probs = [c / len(text) for c in counts.values()]
        return -sum(p * math.log2(p) for p in probs)

    @staticmethod
    def subdomain_count(hostname):
        parts = hostname.split('.')
        return max(0, len(parts) - 2)

    def extract_lexical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts 25 numeric features from raw URL strings."""
        try:
            logging.info("Extracting lexical features from URLs")
            df = df.copy()
            df['url'] = df['url'].apply(html.unescape)
            
            df['url_length'] = df['url'].apply(len)
            df['hostname'] = df['url'].apply(self.get_hostname)
            df['path'] = df['url'].apply(self.get_path)
            df['hostname_length'] = df['hostname'].apply(len)
            df['path_length'] = df['path'].apply(len)
            
            df['count_digits'] = df['url'].apply(lambda x: sum(c.isdigit() for c in x))
            df['count_alphabets'] = df['url'].apply(lambda x: sum(c.isalpha() for c in x))
            df['count_dots'] = df['url'].apply(lambda x: x.count('.'))
            df['count_hyphens'] = df['url'].apply(lambda x: x.count('-'))
            df['count_underscore'] = df['url'].apply(lambda x: x.count('_'))
            df['count_slash'] = df['url'].apply(lambda x: x.count('/'))
            df['count_question_mark'] = df['url'].apply(lambda x: x.count('?'))
            df['count_equal'] = df['url'].apply(lambda x: x.count('='))
            df['count_at'] = df['url'].apply(lambda x: x.count('@'))
            df['count_and'] = df['url'].apply(lambda x: x.count('&'))
            df['count_percent'] = df['url'].apply(lambda x: x.count('%'))
            
            df['url_depth'] = df['path'].apply(lambda x: len([p for p in x.split('/') if p]))
            df['has_ip'] = df['hostname'].apply(self.has_ip)
            df['has_at_symbol'] = df['url'].apply(lambda x: 1 if '@' in x else 0)
            df['has_double_slash_redirect'] = df['url'].apply(self.has_double_slash_redirect)
            df['https_in_hostname'] = df['hostname'].apply(lambda x: 1 if 'http' in x.lower() else 0)
            
            shortening_services = r'(bit\.ly|goo\.gl|tinyurl|t\\.co|ow\\.ly|is\\.gd|buff\\.ly|rebrand\\.ly|shorte\\.st)'
            df['is_shortened'] = df['url'].apply(lambda x: 1 if re.search(shortening_services, x.lower()) else 0)
            df['hyphen_in_domain'] = df['hostname'].apply(lambda x: 1 if '-' in x else 0)
            df['uses_https'] = df['url'].apply(lambda x: 1 if x.startswith('https://') else 0)
            
            df['suspicious_word_count'] = df['url'].apply(self.count_suspicious_words)
            df['url_entropy'] = df['url'].apply(self.calculate_entropy)
            df['subdomain_count'] = df['hostname'].apply(self.subdomain_count)
            
            return df
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        logging.info("Initiating Data Transformation component")
        try:
            # Load train and test data
            train_df = pd.read_csv(self.data_validation_artifact.valid_train_file_path)
            test_df = pd.read_csv(self.data_validation_artifact.valid_test_file_path)

            # Option to downsample during testing to run faster
            # (uncomment or configure if execution on full dataset is too slow)
            # train_df = train_df.sample(20000, random_state=42).reset_index(drop=True)
            # test_df = test_df.sample(5000, random_state=42).reset_index(drop=True)

            # 1. Extract Lexical features
            train_lexical = self.extract_lexical_features(train_df)
            test_lexical = self.extract_lexical_features(test_df)

            # 2. Fit and transform Anomaly Detection Features on train data
            logging.info("Training anomaly feature generator on train dataset")
            # For pipeline testing, run autoencoder with small epochs (e.g. 5 epochs) to be fast
            generator = AnomalyFeatureGenerator(
                random_state=42,
                latent_dim=16,
                ae_epochs=5,  # Reduced from 50 to run pipeline quickly during validation
                ae_batch_size=512,
                ae_lr=1e-3,
                svm_subsample=10000,  # Reduced to be fast
            )
            generator.fit(train_lexical)

            logging.info("Transforming train and test datasets using trained anomaly models")
            train_anomaly = generator.transform(train_lexical)
            test_anomaly = generator.transform(test_lexical)

            # Concatenate lexical features and anomaly features
            train_transformed = pd.concat([train_lexical, train_anomaly], axis=1)
            test_transformed = pd.concat([test_lexical, test_anomaly], axis=1)

            # Drop string helper columns, keep only numeric features and label
            cols_to_drop = ['url', 'hostname', 'path']
            train_final = train_transformed.drop(columns=cols_to_drop)
            test_final = test_transformed.drop(columns=cols_to_drop)

            # Segregate features and target
            target_col = 'label'
            
            X_train = train_final.drop(columns=[target_col]).values.astype(np.float32)
            y_train = train_final[target_col].values.reshape(-1, 1).astype(np.float32)

            X_test = test_final.drop(columns=[target_col]).values.astype(np.float32)
            y_test = test_final[target_col].values.reshape(-1, 1).astype(np.float32)

            # Combine features and label into a single array
            train_arr = np.c_[X_train, y_train]
            test_arr = np.c_[X_test, y_test]

            # Save transformed arrays
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, test_arr)
            logging.info("Saved transformed train and test arrays")

            # Save raw URLs as companion CSV files
            transformed_dir = os.path.dirname(self.data_transformation_config.transformed_train_file_path)
            train_lexical[['url']].to_csv(os.path.join(transformed_dir, "train_urls.csv"), index=False)
            test_lexical[['url']].to_csv(os.path.join(transformed_dir, "test_urls.csv"), index=False)
            logging.info("Saved raw URLs to matching CSV files in transformed folder")


            # Save fitted preprocessor object (Anomaly Feature Generator)
            save_object(self.data_transformation_config.transformed_object_file_path, generator)
            logging.info("Saved transformation preprocessor object")

            # Save models internally inside the preprocessor dir as well
            model_dir_path = os.path.dirname(self.data_transformation_config.transformed_object_file_path)
            generator.save_models(os.path.join(model_dir_path, "models"))

            data_transformation_artifact = DataTransformationArtifact(
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path
            )
            return data_transformation_artifact

        except Exception as e:
            raise CustomException(e, sys)

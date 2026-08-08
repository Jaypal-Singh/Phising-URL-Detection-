import os
from datetime import datetime
from src.constant.phising_pipeline import *

class TrainingPipelineConfig:
    def __init__(self, timestamp=None):
        if timestamp is None:
            timestamp = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")
        self.timestamp = timestamp
        self.pipeline_name = PIPELINE_NAME
        self.artifact_dir = os.path.join(ARTIFACT_DIR, timestamp)
        self.model_dir = "models"
        os.makedirs(self.artifact_dir, exist_ok=True)

class DataIngestionConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_ingestion_dir = os.path.join(training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME)
        self.feature_store_file_path = os.path.join(self.data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR, DATA_INGESTION_FEATURE_STORE_FILE_NAME)
        self.train_file_path = os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TRAIN_FILE_NAME)
        self.test_file_path = os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR, TEST_FILE_NAME)
        self.train_test_split_ratio = DATA_INGESTION_TRAIN_TEST_RATIO
        self.raw_data_dir = os.path.join("data", "raw")

class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_validation_dir = os.path.join(training_pipeline_config.artifact_dir, DATA_VALIDATION_DIR_NAME)
        self.valid_train_file_path = os.path.join(self.data_validation_dir, DATA_VALIDATION_VALID_DIR_NAME, TRAIN_FILE_NAME)
        self.valid_test_file_path = os.path.join(self.data_validation_dir, DATA_VALIDATION_VALID_DIR_NAME, TEST_FILE_NAME)
        self.invalid_train_file_path = os.path.join(self.data_validation_dir, DATA_VALIDATION_INVALID_DIR_NAME, TRAIN_FILE_NAME)
        self.invalid_test_file_path = os.path.join(self.data_validation_dir, DATA_VALIDATION_INVALID_DIR_NAME, TEST_FILE_NAME)
        self.drift_report_file_path = os.path.join(self.data_validation_dir, DATA_VALIDATION_DRIFT_REPORT_DIR, DATA_VALIDATION_DRIFT_REPORT_FILE_NAME)
        self.schema_file_path = SCHEMA_FILE_PATH

class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_transformation_dir = os.path.join(training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME)
        self.transformed_train_file_path = os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, TRANSFORMED_TRAIN_FILE_NAME)
        self.transformed_test_file_path = os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR, TRANSFORMED_TEST_FILE_NAME)
        self.transformed_object_file_path = os.path.join(self.data_transformation_dir, DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR, PREPROCESSING_OBJECT_FILE_NAME)

class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.model_trainer_dir = os.path.join(training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME)
        self.trained_model_file_path = os.path.join(self.model_trainer_dir, MODEL_TRAINER_FILE_PATH, MODEL_TRAINER_FILE_NAME)
        self.expected_accuracy = MODEL_TRAINER_EXPECTED_SCORE
        self.model_dir = training_pipeline_config.model_dir
        
        # Deep Learning Hyperparameters
        self.batch_size = 32
        self.epochs = 3
        self.learning_rate = 2e-5
        self.max_length = 128
        #  self.freeze_bert = True
        # self.max_training_samples = 10000
        self.freeze_bert = False
        self.max_training_samples = None  # None = Train on FULL dataset (No sample capping for GPU execution)


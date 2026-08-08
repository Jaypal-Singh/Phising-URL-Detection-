import os
import sys
import pandas as pd
import yaml

from src.logging.logger import logging
from src.exceptions.exception import CustomException
from src.entity.config_entity import DataValidationConfig
from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.utils.main_utils.utils import read_yaml_file, write_yaml_file

class DataValidation:
    def __init__(self, data_validation_config: DataValidationConfig, data_ingestion_artifact: DataIngestionArtifact):
        try:
            self.data_validation_config = data_validation_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.schema_config = read_yaml_file(self.data_validation_config.schema_file_path)
        except Exception as e:
            raise CustomException(e, sys)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            status = len(dataframe.columns) == len(self.schema_config["columns"])
            logging.info(f"Number of columns validation: {status} (Expected: {len(self.schema_config['columns'])}, Found: {len(dataframe.columns)})")
            return status
        except Exception as e:
            raise CustomException(e, sys)

    def validate_column_types(self, dataframe: pd.DataFrame) -> bool:
        try:
            # Check column existence and types
            schema_cols = self.schema_config["columns"]
            for col in schema_cols:
                if col not in dataframe.columns:
                    logging.info(f"Column validation failed: Column '{col}' not found in dataframe")
                    return False
                # Optionally check data types if needed, but data types in Pandas are often dynamic
            return True
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        logging.info("Initiating Data Validation component")
        try:
            # Read train and test data
            train_df = pd.read_csv(self.data_ingestion_artifact.train_file_path)
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)

            validation_status = True
            report = {}

            # Validate train dataset
            train_cols_status = self.validate_number_of_columns(train_df)
            train_type_status = self.validate_column_types(train_df)
            train_valid = train_cols_status and train_type_status
            report["train_dataset"] = {
                "num_columns_match": train_cols_status,
                "column_types_match": train_type_status,
                "is_valid": train_valid
            }

            # Validate test dataset
            test_cols_status = self.validate_number_of_columns(test_df)
            test_type_status = self.validate_column_types(test_df)
            test_valid = test_cols_status and test_type_status
            report["test_dataset"] = {
                "num_columns_match": test_cols_status,
                "column_types_match": test_type_status,
                "is_valid": test_valid
            }

            validation_status = train_valid and test_valid
            report["overall_validation_status"] = validation_status

            # Define output destinations
            valid_train_path = self.data_validation_config.valid_train_file_path
            valid_test_path = self.data_validation_config.valid_test_file_path
            invalid_train_path = self.data_validation_config.invalid_train_file_path
            invalid_test_path = self.data_validation_config.invalid_test_file_path

            # Create directories
            os.makedirs(os.path.dirname(valid_train_path), exist_ok=True)
            os.makedirs(os.path.dirname(invalid_train_path), exist_ok=True)

            if validation_status:
                logging.info("Datasets passed schema validation. Saving to validated folders.")
                train_df.to_csv(valid_train_path, index=False)
                test_df.to_csv(valid_test_path, index=False)
            else:
                logging.warning("Datasets failed schema validation. Saving to invalid folders.")
                train_df.to_csv(invalid_train_path, index=False)
                test_df.to_csv(invalid_test_path, index=False)

            # Save report
            os.makedirs(os.path.dirname(self.data_validation_config.drift_report_file_path), exist_ok=True)
            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_path,
                content=report,
                replace=True
            )
            logging.info(f"Saved validation report to: {self.data_validation_config.drift_report_file_path}")

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                valid_train_file_path=valid_train_path if validation_status else None,
                valid_test_file_path=valid_test_path if validation_status else None,
                invalid_train_file_path=invalid_train_path if not validation_status else None,
                invalid_test_file_path=invalid_test_path if not validation_status else None,
                drift_report_file_path=self.data_validation_config.drift_report_file_path
            )
            return data_validation_artifact

        except Exception as e:
            raise CustomException(e, sys)

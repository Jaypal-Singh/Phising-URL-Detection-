import sys
from src.pipeline.training_pipeline import TrainPipeline
from src.logging.logger import logging

def main():
    try:
        logging.info("Starting run_pipeline.py execution")
        train_pipeline = TrainPipeline()
        train_pipeline.run_pipeline()
        print("\n" + "=" * 50)
        print("  TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("  Trained models saved under 'models/' directory.")
        print("  Artifact datasets stored under 'Artifacts/' directory.")
        print("=" * 50 + "\n")
    except Exception as e:
        logging.error(f"Error during training pipeline execution: {e}")
        print(f"\n[!] Pipeline Execution Failed: {e}\n")
        sys.exit(1)

if __name__ == "__main__":
    main()

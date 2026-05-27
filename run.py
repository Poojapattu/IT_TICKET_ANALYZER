# run.py
import subprocess
import sys
import os

def run_pipeline():
    """Run the complete pipeline"""
    print("="*60)
    print("IT Support Ticket Analyzer - Complete Pipeline")
    print("="*60)
    
    # Step 1: Train models
    print("\n📚 Step 1: Training Models...")
    subprocess.run([sys.executable, "train_models.py"])
    
    # Step 2: Launch dashboard
    print("\n🚀 Step 2: Launching Dashboard...")
    subprocess.run(["streamlit", "run", "app_enhanced.py"])

if __name__ == "__main__":
    run_pipeline()
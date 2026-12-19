"""
train_classifier.py  —  run this script to train the ML model.

Usage:
    python train_classifier.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.risk_classifier import train_and_evaluate

if __name__ == "__main__":
    train_and_evaluate()

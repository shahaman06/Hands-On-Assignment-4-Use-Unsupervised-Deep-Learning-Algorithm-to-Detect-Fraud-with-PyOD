"""
Fraud Detection using AutoEncoder (PyOD) with Hyperparameter Tuning

Author: Your Name
Description:
This script builds a fraud detection model using AutoEncoder from PyOD.
Hyperparameters 'epochs' and 'batch_size' can be tuned for performance.
"""

import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt


def load_data(filepath="creditcard.csv"):
    """Load dataset from CSV file."""
    return pd.read_csv(filepath)


def preprocess_data(data):
    """Scale features and split dataset."""
    X = data.drop("Class", axis=1)
    y = data["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)


def build_model(contamination_rate=0.001, epochs=30, batch_size=64):
    """
    Initialize AutoEncoder model.
    No custom layers; architecture is internal to PyOD.
    """
    model = AutoEncoder(
        contamination=contamination_rate,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance using classification report and ROC-AUC."""
    y_pred = model.predict(X_test)
    y_scores = model.decision_function(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    auc_score = roc_auc_score(y_test, y_scores)
    print(f"ROC-AUC Score: {auc_score:.4f}")

    return y_scores


def plot_scores(scores):
    """Plot histogram of anomaly scores (reconstruction errors)."""
    plt.figure(figsize=(8,5))
    plt.hist(scores, bins=50, color='skyblue', edgecolor='black')
    plt.title("Anomaly Score Distribution")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Frequency")
    plt.show()


def main():
    print("Loading dataset...")
    data = load_data()

    print("Preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess_data(data)

    # Hyperparameter tuning example
    epochs_list = [20, 30, 50]
    batch_sizes = [32, 64, 128]

    best_auc = 0
    best_params = {}

    for epochs in epochs_list:
        for batch_size in batch_sizes:
            print(f"\nTraining model with epochs={epochs}, batch_size={batch_size}...")
            model = build_model(epochs=epochs, batch_size=batch_size)
            model.fit(X_train)
            y_scores = evaluate_model(model, X_test, y_test)
            auc = roc_auc_score(y_test, y_scores)

            if auc > best_auc:
                best_auc = auc
                best_params = {"epochs": epochs, "batch_size": batch_size}

    print(f"\nBest ROC-AUC achieved: {best_auc:.4f} with params {best_params}")

    # Train final model with best params
    print("\nTraining final model with best hyperparameters...")
    final_model = build_model(**best_params)
    final_model.fit(X_train)
    final_scores = evaluate_model(final_model, X_test, y_test)
    plot_scores(final_scores)


if __name__ == "__main__":
    main()
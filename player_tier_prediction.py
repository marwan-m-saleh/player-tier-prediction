#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: app1.ipynb
Conversion Date: 2025-12-16T20:16:32.806Z
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# we read the csv file then clean data
df = pd.read_csv("dataset_-_2020-09-24.csv")
df = df.fillna(0) # any row that is blank, a zero is added inside of it
df = df[df["Position"] != "Goalkeeper"].copy() # remove the goalkeepers

print("Dataset loaded:", df.shape)
print("Positions:", df["Position"].unique())


# choose and assign features to relevant positions

POSITION_FEATURES = {
    "Forward": [
        "Appearances", "Goals", "Shots", "Shots on target",
        "Headed goals", "Penalties scored", "Hit woodwork"
    ],
    "Midfielder": [
        "Appearances", "Goals", "Assists", "Passes",
        "Big chances created", "Accurate long balls", "Interceptions"
    ],
    "Defender": [
        "Appearances", "Tackles", "Interceptions", "Clearances",
        "Blocked shots", "Last man tackles"
    ]
}

#tiers creation and thier names, will be used after clustring
TIERS = ["Risk", "Squad", "World Class", "Legendary"]


MODEL_FACTORIES = {
    "KNN": lambda: KNeighborsClassifier(n_neighbors=7),
    "SVM": lambda: SVC(kernel="rbf", class_weight="balanced"),
    "Decision Tree": lambda: DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Random Forest": lambda: RandomForestClassifier( n_estimators=200, class_weight="balanced", random_state=42)            
}

#store our best model for each postion and thier respective accuracies

BEST_MODELS = {}
SCALERS = {}
ACCURACIES = {}


#training for each position

for position, features in POSITION_FEATURES.items():
    print(f"\n=== Processing {position} ===")

    pos_df = df[df["Position"] == position].copy()
    X = pos_df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # clustring part
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    
    clusters = kmeans.fit_predict(X_scaled)

    pos_df["Cluster"] = clusters
    
    # Rank clusters by mean performance
    cluster_scores = pos_df.groupby("Cluster")[features].mean().mean(axis=1)
    
    ranked_clusters = cluster_scores.sort_values().index.tolist()

    cluster_to_tier = {
        ranked_clusters[i]: TIERS[i] for i in range(4)
    }

    pos_df["Tier"] = pos_df["Cluster"].map(cluster_to_tier)

    y = pos_df["Tier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    SCALERS[position] = scaler
    ACCURACIES[position] = {}

    best_acc = 0
    best_model = None
    best_name = None

    # we train models themselvs now as we just created our 4 labels and assigned them to our tiers
    for name, factory in MODEL_FACTORIES.items():
        model = factory()
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        ACCURACIES[position][name] = acc
        print(f"{name}: {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name

    BEST_MODELS[position] = best_model
    print(f"Best model for {position}: {best_name} ({best_acc:.3f})")

#graph creation

for position, results in ACCURACIES.items():
    plt.figure(figsize=(8, 5))
    plt.bar(results.keys(), results.values())
    plt.title(f"Model Comparison for {position}")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.show()


#user input to test models 

print("\n" + "="*50)
print("PLAYER TIER PREDICTION")
print("="*50)

while True:
    user_position = input("Choose position (Forward / Midfielder / Defender): ").strip().capitalize()
    if user_position in POSITION_FEATURES:
        break
    print("Invalid position.")

user_data = {}
print("\nEnter player statistics:")
for feature in POSITION_FEATURES[user_position]:
    user_data[feature] = float(input(f"{feature}: "))

input_df = pd.DataFrame([user_data])
scaler = SCALERS[user_position]
X_user = scaler.transform(input_df)

model = BEST_MODELS[user_position]
prediction = model.predict(X_user)

print("\n" + "="*50)
print(f"Predicted Tier: {prediction[0]}")
print("="*50)
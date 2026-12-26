# Football Player Tier Prediction

A machine learning project that places football players into four tiers (**Risk**, **Squad**, **World Class** and **Legendary**) from their career statistics. Forwards, midfielders and defenders each get their own features and their own model.

## How it works

1. **Clean the data.** Blank values become 0 and goalkeepers are removed, which leaves 502 players.
2. **Pick features by position** and standardize them with `StandardScaler`.
3. **Create the tiers.** K-Means splits each position into 4 clusters. The clusters are ranked by their average statistics and named from Risk to Legendary.
4. **Train four classifiers** on an 80/20 stratified split: KNN, SVM (RBF), Decision Tree and Random Forest.
5. **Keep the most accurate model** for each position and use it to predict the tier of a new player.

| Position | Features |
|---|---|
| Forward | Appearances, Goals, Shots, Shots on target, Headed goals, Penalties scored, Hit woodwork |
| Midfielder | Appearances, Goals, Assists, Passes, Big chances created, Accurate long balls, Interceptions |
| Defender | Appearances, Tackles, Interceptions, Clearances, Blocked shots, Last man tackles |

## Results

Test accuracy from the saved notebook run:

| Model | Forward | Midfielder | Defender |
|---|---|---|---|
| KNN | **0.955** | 0.925 | 0.846 |
| SVM | 0.909 | **1.000** | 0.923 |
| Decision Tree | 0.909 | 0.925 | **0.949** |
| Random Forest | 0.909 | 0.925 | 0.923 |

Random Forest scores can differ slightly between scikit-learn versions.

![Forward](docs/images/accuracy-forward.png)
![Midfielder](docs/images/accuracy-midfielder.png)
![Defender](docs/images/accuracy-defender.png)

## Run it

```sh
pip install -r requirements.txt
python player_tier_prediction.py
```

Run it from the repository folder so it can find the dataset. The script trains the models and shows one chart per position. Close each chart to continue, then enter a position and the player's statistics.

You can also open `player_tier_prediction.ipynb` in Jupyter.

### Sample output

![Midfielder predicted as Legendary](docs/images/sample-midfielder.jpeg)
![Defender predicted as World Class](docs/images/sample-defender.jpeg)
![Forward predicted as Risk](docs/images/sample-forward-1.jpeg)

## Repository layout

```
player_tier_prediction.py      Script
player_tier_prediction.ipynb   Notebook with saved outputs
dataset_-_2020-09-24.csv       Player statistics
requirements.txt               Python packages
docs/                          Project report and images
```

## Limitations

- The tiers come from clustering, not from expert ratings. Accuracy shows how well a model reproduces those clusters, not how good a player really is.
- Statistics are career totals, so players with long careers tend to rank higher.
- The test sets are small, and the best model is chosen on the same test set that is reported.

## Team

Omar Mohamed Mustafa, Abdelhamed Mohamed, Omar Nagy El Naggar, Abdelrahman Noah and Marwan Mohamed.

Built for CSE263 (Machine Learning and Pattern Recognition). See the [project report](docs/project-report.docx).

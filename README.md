# Marathon finish-time predictor: an MLP vs an RBF network, both in plain NumPy

Given 19 things about a runner (weekly mileage, long-run distance, adherence, resting heart rate, injuries, sleep and so on), predict their marathon time. Two models are written from scratch with no ML framework, compared honestly, and served behind a small Flask form that shows both predictions side by side.

![comparison](plot5_comparison.png)

## Models

**Fully connected network, 19 → 64 → 32 → 1.** He initialisation, ReLU, mini-batch gradient descent (batch 256) on standardised inputs and targets. Forward and backward passes are hand-written in [`train.py`](train.py).

**RBF network.** Gaussian centres come from my own k-means implementation, a shared width equal to the mean distance from each point to its nearest centre, and the output weights are solved in closed form with ridge regression: $(\Phi^\top\Phi + \lambda I)\,w = \Phi^\top y$. No gradient descent is needed for the output layer.

## Results (2,000 held-out runners)

| | RMSE | MAE | R² |
|---|---|---|---|
| MLP | 26.0 min | 20.9 min | 0.39 |
| **RBF (80 centres)** | **23.9 min** | **19.1 min** | **0.48** |

The simpler model won. With 8,000 training rows and fairly smooth relationships, a convex least-squares fit on good features beat a network that has to find its own features through SGD. An R² below 0.5 also says something honest about the data: training logs explain only about half of race-day variance, and the rest is weather, pacing and the day itself.

The other plots cover the ablations: loss curves, predicted vs actual, MLP depth and width, number of RBF centres, learning rate, and the error distribution.

## Run

```bash
pip install -r requirements.txt
python marathon_app.py            # http://localhost:5000, uses the saved model.pkl
```

To retrain, put the CSV at `train.csv` (columns listed in `FEATURES` in `train.py`; I used an 80k-row runner dataset sampled down to 10k) and run `python train.py`.

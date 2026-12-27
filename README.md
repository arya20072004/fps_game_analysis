# FPS Game Analytics

Two Streamlit dashboards built from the statistics of 277 players on 60 teams. One explores the data. The other picks a winner between two teams.

**The winner prediction uses simulated matches, not real ones.** The data has player statistics but no match results, so we made up a rule to decide who wins. The models learn that rule. They don't show who would win a real game.

A four-person student project, July 2025.

## The dashboards

**Player statistics** (`apps/dashboard.py`)
- Top 10 teams by average combat score (ACS)
- How combat scores are spread across players
- How the statistics relate to each other
- Top 10 players by kill/death ratio

**Winner prediction** (`apps/dashboard2.py`)
- Pick two teams and one of four models
- See the predicted winner and the model's confidence

## How the prediction works

1. Average each team's combat score (ACS), damage per round (ADR), kill/death ratio and kill participation.
2. Pair every team with every other team, which gives 1,770 made-up matches.
3. Call the team with the higher ACS + ADR the winner.
4. Train four models to predict that winner from the two teams' averages.

ACS and ADR are also given to the models, so the answer can be worked out directly from their inputs. High accuracy is expected here. It means a model copied the rule well.

| Model | Matches the rule | On teams it never saw |
|---|---|---|
| Random Forest | 98% | 96% |
| SVM | 98% | 95% |
| Gradient Boosting | 98% | 95% |
| Naive Bayes | 88% | 75% (varies from 42% to 92%) |

The first column uses 354 held-out matches, but every team in them also appears in training. The second holds out 12 teams completely and averages five random draws. Always guessing the more common result gets 55% on the 354 matches.

This README used to list 91%, 89%, 84% and 78%. Rerunning the training script and testing the saved models both give the numbers above, so the old ones have been replaced. The winner dashboard still shows the old ones.

## Run it

Tested with Python 3.12 on Windows.

```bash
git clone https://github.com/arya20072004/fps_game_analysis.git
cd fps_game_analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt scikit-learn==1.6.1
```

The saved models need scikit-learn 1.6.1. Two of them don't load in the newest version.

**Fix the file paths first.** In `apps/dashboard.py`, `apps/dashboard2.py` and `scripts/train_winmod.py`, change `/data/` to `data/` and `/models/` to `models/`. Without this, they look in the wrong folder and stop with an error.

Then run these from the project folder:

```bash
streamlit run apps/dashboard.py       # player statistics
streamlit run apps/dashboard2.py      # winner prediction
python scripts/train_winmod.py        # retrain the four models (optional)
```

## Known limits

- **No real match results.** A useful predictor would need them.
- **Swapping the two teams can change the predicted winner.** Naive Bayes did this in 34% of the 300 pairs we checked, and the other models in 1% to 5%.
- **The raw data isn't here.** `scripts/FPSgame.py` shows how it was cleaned, but it can't be rerun without the original file.
- **The data's source isn't recorded** in this repo.

## Files

| Path | What it is |
|---|---|
| `apps/` | The two dashboards |
| `apps/individual_predictors/` | Earlier versions, one per model |
| `data/` | Cleaned player statistics |
| `models/` | Saved models |
| `scripts/` | Data cleaning and model training |

## Team

- Arya Borhade ([@arya20072004](https://github.com/arya20072004))
- Abhir Bengali ([@Plasma008](https://github.com/Plasma008))
- Aarya Yadav ([@Aarya2304](https://github.com/Aarya2304))
- Tirth Upadhyay ([@Tirth-Upadhyay](https://github.com/Tirth-Upadhyay))

## Built with

Python, pandas, scikit-learn, Streamlit, seaborn, Matplotlib

# Data

Trial-level data of the two experiments, every participant who completed the session
(Experiment 1: 47, Experiment 2: 56). Exclusions are not applied here: they are applied by
the analysis (`valconf/config.py`, `EXCLUSION`), which leaves 31 and 41 participants. Who is
excluded, and why, is in `results/experimentN/participants.csv`.

The tables were made from the raw session files by `scripts/preprocess_raw_data.py`. They hold
only what the analysis uses; participant names, demographics and session timestamps are not
included. Participants are labelled `sub01`, `sub02`, ... within each experiment.

Foods are numbered 1&ndash;64; `experiment/stimuli.csv` gives each food's Food-pics Extended image
number and description.

## `experimentN/ratings.csv` &mdash; rating phase

One row per rating: 64 foods &times; 3 rounds per participant.

| column | meaning |
| --- | --- |
| `subject` | participant (`sub01`, ...) |
| `round` | rating round, 1&ndash;3 |
| `order` | position of the rating within its round (foods were shuffled in every round) |
| `item` | food, 1&ndash;64 |
| `rating` | *How much would you want to eat this food item?*, slider from "Not at all" to "Very much", coded 0&ndash;100 |

## `experimentN/choices.csv` &mdash; main task

One row per trial: 600 per participant.

| column | meaning |
| --- | --- |
| `subject` | participant |
| `trial` | trial number, 1&ndash;600 |
| `item_left`, `item_middle`, `item_right` | Experiment 1: the food at each screen position |
| `item_top`, `item_bottom_left`, `item_bottom_right` | Experiment 2: the food at each screen position |
| `chosen_position` | position of the chosen food (`left` / `middle` / `right`, or `top` / `bottom_left` / `bottom_right`) |
| `chosen_item` | the chosen food, 1&ndash;64 |
| `confidence` | confidence rating, 1 (lowest) to 4 (highest) |
| `rt_choice` | choice response time (ms) |
| `rt_confidence` | confidence response time (ms) |

Confidence question: Experiment 1, *How confident are you that the choice you made is the one you
most want to eat?*; Experiment 2, *How confident are you that you'll make the same choice if given
these 3 items again?*

Trials with a choice response time outside 200&ndash;5,000 ms are removed by the analysis
(`valconf/config.py`, `RT_MIN_MS` and `RT_MAX_MS`), not here.

## Loading

```python
from valconf import data

ratings = data.ratings("exp1")                   # the whole table
prep = data.load_subject("exp1", "sub02")        # one participant, RT filter applied
prep["item_stats"]                               # each food's mean and SD of its three ratings
prep["trial_items"], prep["trial_chosen_pos"], prep["trial_conf"]
```

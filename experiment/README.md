# Experiment code

The two experiments were run online with [jsPsych 7.3](https://www.jspsych.org/) (loaded from
unpkg) and a small PHP script that saves each session as a CSV file.

| folder | experiment | layout of the three foods | confidence question |
| --- | --- | --- | --- |
| `experiment1/` | Experiment 1 | one row: left, middle, right | *How confident are you that the choice you made is the one you most want to eat?* |
| `experiment2/` | Experiment 2 | triangle: top, bottom left, bottom right | *How confident are you that you'll make the same choice if given these 3 items again?* |

Each session: virtual chin-rest calibration (`card.png` is the credit-card image it uses), a
familiarization pass through the 64 foods, three rounds of value ratings (continuous slider,
"Not at all" to "Very much", coded 0&ndash;100), then 600 choice trials (800 ms fixation,
three foods, untimed choice, untimed 1&ndash;4 confidence rating).

Two small differences besides the layout and the question: the rating slider started at a
random position anywhere on the scale in Experiment 1 and near the middle (40&ndash;60) in
Experiment 2, and Experiment 2 added an instruction to keep the scale ends for one or two foods.

The scripts are the versions that collected the data, except that the participant-information
page no longer asks for the participant's name (it still asks for age, gender, handedness and
vision).

## Food images

The 64 foods are images from the Food-pics Extended database (Blechert et al., 2019,
<https://psycharchives.org/en/item/1a2c450b-2819-43ff-aa7e-3ebcd874393f>), which are not redistributed here.
`stimuli.csv` lists them:

| column | meaning |
| --- | --- |
| `item` | the food's number in the task and in `data/` (1&ndash;64) |
| `foodpics_image_no` | its image number in Food-pics Extended (`0357.jpg` = 357) |
| `description` | the database's English description |

To run the tasks (or draw Figure 1), download the database and copy the images in:

```bash
python experiment/prepare_stimuli.py --foodpics PATH/TO/FOODPICS_IMAGES
```

This fills `experiment1/Stimulus/` and `experiment2/Stimulus/` with `1.jpg` ... `64.jpg`.

## Running a task locally

```bash
cd experiment/experiment1
php -S localhost:8000
```

then open <http://localhost:8000>. Sessions are saved by `save_data.php` to a `data/` folder
next to it. The raw session files contain information that identifies participants; the
shared data in `../data/` were made from them by `scripts/preprocess_raw_data.py`.

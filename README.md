# Real-Time Human Activity Recognition and Fall Detection

An educational deep-learning project for pose-based video classification. It combines MediaPipe Pose Landmarker with two independently trained LSTM models:

1. **Activity recognition** predicts one of five action labels from the selected UCF101 subset.
2. **Fall detection** estimates whether a sequence is normal or contains a fall, using the UR Fall Detection Dataset (URFD).

The current Python command-line application samples a complete clip and produces clip-level predictions. It is not a continuous webcam-streaming system. The activity and fall models were trained on different datasets, so the fall probability may not generalize to video settings unlike URFD.

## Project goals

This project demonstrates a complete pose-based deep-learning workflow:

- Prepare labeled videos or image sequences and convert them into pose-feature CSVs.
- Extract 33 body landmarks from 30 frames per sequence.
- Normalize pose coordinates and calculate frame-to-frame movement.
- Train separate LSTM models for action classification and fall detection.
- Evaluate predictions with class-level metrics and confusion matrices.
- Visualize pose landmarks, predicted actions, model confidence, and movement.
- Run inference on a video and save an annotated result.

The models learn only from the provided labels and examples. Adding an activity name to a list does not teach the model that activity; representative labeled training clips are required.

## System overview

```text
Input video or extracted image sequence
                |
       Sample 30 frames
                |
      MediaPipe Pose Landmarker
                |
  33 landmarks: x, y, z, visibility
                |
 Normalize around hips and torso scale
                |
    Add frame-to-frame motion values
                |
        30 frames x 264 values
           /             \
 Activity LSTM         Fall LSTM
     |                    |
5-class label       normal / fall score
           \             /
    Annotated video and JSON summary
```

## Supported activity classes

| ID | Class | UCF101 category |
|---:|---|---|
| 0 | BodyWeightSquats | Body Weight Squats |
| 1 | BoxingPunchingBag | Boxing Punching Bag |
| 2 | Lunges | Lunges |
| 3 | Punch | Punch |
| 4 | WalkingWithDog | Walking with a dog |

The activity model does not currently support standalone walking, running, sitting, standing, or general fighting. `Punch` and `BoxingPunchingBag` are separate boxing-related labels in this subset. Falling is handled by the separate binary fall model.

## Model and feature design

MediaPipe produces 33 landmarks per frame. Each landmark contributes normalized `x`, `y`, `z`, and visibility, giving 132 pose values. The preprocessing centers the coordinates at the midpoint of the hips and divides by torso length when landmarks are visible. The motion branch stores frame-to-frame differences of those pose values, adding another 132 values.

Each model receives a tensor shaped `(30, 264)`: 30 sampled frames, with 132 pose features and 132 motion features per frame.

| Model | Architecture | Output |
|---|---|---|
| Activity | 2-layer LSTM, 128 hidden units, dropout 0.2 | 5 action classes |
| Fall | 2-layer LSTM, 64 hidden units, dropout 0.3 | `normal`, `fall` |

Both models use Adam with learning rate `0.001`. The action training script uses batch size 16, up to 25 epochs, and early stopping after five unimproved validation epochs. The fall script uses batch size 8, class-weighted cross-entropy, up to 30 epochs, and early stopping after six unimproved epochs.

## Datasets

### Activity recognition: UCF101

The project selects 80 videos per class, where available, from five UCF101 categories. The project CSV contains one row per sampled frame:

```text
video, label, frame, feature_0, ..., feature_131
```

The activity split groups clips by the UCF source-group identifier where it can be read from the video filename. This helps keep related clips out of both training and validation. UCF101 is a general action-recognition dataset; it does not include all actions in the original project idea.

Dataset page: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php)

### Fall detection: URFD

URFD provides 30 fall sequences and 40 activities-of-daily-living sequences. The project uses the camera 0 RGB image sequences, samples 30 frames from each sequence, and labels them `fall` or `normal`.

The URFD pose CSV has one row per sampled frame:

```text
sequence, label, frame, feature_0, ..., feature_131
```

URFD is licensed for non-commercial academic use. Review the [official dataset page and license](https://fenix.ur.edu.pl/mkepski/ds/uf.html) before sharing or redistributing data.

### Local data layout

The GitHub repository does not include raw videos or pose CSVs. For local training, put existing CSVs here:

```text
data/
  ucf101_pose_dataset.csv
  urfd_pose_dataset.csv
```

For inference, keep downloaded model checkpoints here:

```text
models/
  activity_lstm_best.pt
  fall_lstm_best.pt
```

`data/`, model checkpoints, raw videos, and generated results are excluded by `.gitignore`.

## Project files

```text
activity_models.py              # LSTM architectures and checkpoint loading
dataset_loader.py                # CSV loading and sequence feature assembly
pose_features.py                 # MediaPipe extraction, normalization, motion
train_activity_model.py          # Five-class action training
train_fall_model.py              # Binary fall training
predict_video.py                 # Video inference and annotated output
activity_recognition_colab.ipynb # Colab download, training, evaluation, visuals
README.md                        # Project guide
requirements.txt                 # Python dependencies
.gitignore                       # Excludes large/local artifacts
```

## Run in Google Colab

1. Open `activity_recognition_colab.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type** and choose a GPU if available.
3. Run cells from top to bottom to download the data, create pose CSVs, train, and visualize results.
4. Download model checkpoints and outputs before the Colab runtime ends.

If you already have `ucf101_pose_dataset.csv` and `urfd_pose_dataset.csv`, upload them to Colab and skip raw dataset download and pose extraction. Resume at the cells that prepare the activity and fall sequences.

The full UCF101 archive is large and the URFD cell downloads multiple sequence archives. Check available Colab storage before downloading raw data.

## Run the Python modules locally

Use Python 3.10–3.12. Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Train from prepared pose CSVs

```bash
python train_activity_model.py --csv data/ucf101_pose_dataset.csv
python train_fall_model.py --csv data/urfd_pose_dataset.csv
```

The scripts save checkpoints in `models/` by default. Override paths with `--output` if needed.

### Predict an input video

```bash
python predict_video.py \
  --video path/to/input_video.avi \
  --activity-checkpoint models/activity_lstm_best.pt \
  --fall-checkpoint models/fall_lstm_best.pt \
  --output results/prediction.mp4
```

Change the fall alert threshold with `--fall-threshold 0.4`. The script downloads MediaPipe's lightweight pose model if it is missing from `models/`.

## Outputs

- `models/activity_lstm_best.pt` — activity model checkpoint.
- `models/fall_lstm_best.pt` — fall model checkpoint.
- `results/prediction.mp4` — annotated clip with the predicted action and fall score.
- `results/prediction.json` — input path, action label/confidence, fall probability, threshold, and alert decision.
- `activity_results_grid.png` — sample UCF101 frames, skeleton overlays, labels, confidence.
- `activity_feature_explanation.png` — pose skeleton, class-confidence bars, landmark-motion heatmap.
- Training logs, classification reports, and confusion matrices — printed by notebook/scripts.

Output paths are relative to the current working directory unless an explicit path is supplied. Colab storage is temporary; download artifacts to keep them.

## Evaluation

The Colab runs produced the following results:

| Model | Reported metric | Validation sample |
|---|---:|---:|
| Activity | 73% accuracy in one classification report | 74 clips |
| Fall | 93% accuracy; 91.7% balanced accuracy | 14 sequences |

The fall model missed one of six fall sequences. Activity training logs from a separate notebook state showed a different validation count and score. Treat all values as provisional until the clean notebook is rerun with a fixed split and the final metrics are recorded from that same run.

Accuracy alone can hide a missed action. Inspect class-level precision, recall, F1, confusion matrices, and prediction visualizations. The fall validation set is particularly small: one clip changes the fall recall by about 17 percentage points.

## Troubleshooting

| Issue | What to check |
|---|---|
| CSV file not found | Place it under `data/` or pass the correct `--csv` path. |
| Checkpoint not found | Put the `.pt` file under `models/` or pass a checkpoint path. |
| Missing action labels | Confirm the action CSV has all five labels and multiple videos per class. |
| Wrong feature dimensions | Each sequence must have 30 frame rows and 132 pose values per row before motion features are added. |
| MediaPipe model download fails | Check network access; the `.task` model is downloaded automatically on first inference. |
| CUDA out-of-memory during training | Lower batch size or use a GPU with more memory. |
| Black or unplayable MP4 preview | Re-encode the output to H.264 with FFmpeg (`libx264`, `yuv420p`). |
| Fall predictions vary across settings | The fall training data is small and indoor; camera and environment shifts can change results. |

## Limitations and responsible use

- The activity model can predict only its five trained classes.
- The fall model was trained on 70 URFD sequences from a limited recording setup.
- A single pose sequence may miss context such as nearby objects or interactions.
- The models may fail under occlusion, low visibility, unusual camera angles, or different environments.
- Confidence scores are not guarantees; false alerts and missed falls are possible.
- This prototype should not be used for emergency response, medical decisions, or safety-critical monitoring.
- The standalone Python CLI is clip-level. Continuous real-time webcam streaming remains future work.

## Possible extensions

- Add representative labeled videos for running, sitting, standing, and fighting.
- Expand and diversify fall data across participants, rooms, views, and camera conditions.
- Tune the fall threshold on a dedicated validation set to measure recall and false-alert rate.
- Add temporal smoothing and a live camera application.
- Compare LSTM against ST-GCN using identical group-separated splits.
- Add uncertainty displays and human review for low-confidence predictions.
- Evaluate all models on a held-out test set from unseen source groups and environments.

## References

- [UCF101 dataset page](https://www.crcv.ucf.edu/data/UCF101.php)
- [UR Fall Detection Dataset and license](https://fenix.ur.edu.pl/mkepski/ds/uf.html)
- Kwolek, B. and Kępski, M. “Human fall detection on embedded platform using depth maps and wireless accelerometer.” *Computer Methods and Programs in Biomedicine*, 117(3), 2014, 489–501.

## Author

PRITHIYADARSHAN T  
Computer Science and Engineering (Artificial Intelligence & Machine Learning)  
GitHub: https://github.com/prithyadarshan

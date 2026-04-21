# Plant Disease Detector

This folder now contains a simple Flask frontend and API for the plant-disease notebook in `Minor_Model.ipynb`.

## Notebook analysis

- The notebook is a training notebook, not a deployment notebook.
- Images are resized to `128x128` and normalized with `rescale=1./255`.
- Training uses `ImageDataGenerator` with:
  - `validation_split=0.2`
  - `shear_range=0.2`
  - `zoom_range=0.2`
  - `horizontal_flip=True`
- The notebook reports `21,221` images across `15` classes.
- The observed split in the output cells is `16,983` training images and `4,238` validation images.
- The final model that is actually compiled and trained is:
  - `Conv2D(32) -> MaxPool`
  - `Conv2D(64) -> MaxPool`
  - `Flatten -> Dense(128, relu) -> Dense(15, softmax)`
- There is an earlier notebook cell that defines a different binary/3-convolution model, but that is not the model later trained and saved.
- The 10-epoch run peaks around `73.7%` validation accuracy and finishes around `72.5%`.
- The notebook saves `plant_disease_model.h5`, but that file is not present in this folder right now.

## Files added

- `app.py`: Flask app and API routes
- `plant_disease_service.py`: notebook analysis, model loading, preprocessing, and prediction logic
- `templates/index.html`: upload UI and results page
- `static/styles.css`: frontend styling
- `static/app.js`: frontend behavior
- `class_names.json`: configurable label order for the 15 output classes
- `requirements.txt`: minimal dependencies for this app

## Important assumption

The app now prefers the real dataset folders in `Project/plantvillage/` when that directory exists, so the class order matches the training directory names automatically.

`class_names.json` has also been updated to the same 15-class order as the detected dataset so it remains a correct fallback if the dataset folder is unavailable later.

## Before you run it

Install the local dependencies with the Conda Python visible on this machine:

```powershell
cd "D:\Projects Under Miniconda\Minor"
C:\Users\dushy\miniconda3\python.exe -m pip install -r requirements.txt
```

Then place one of these files inside `D:\Projects Under Miniconda\Minor\model_assets\`:

- `plant_disease_model.h5`
- `plant_disease_model.keras`

You should export the final 15-class model from the notebook, not the earlier binary experiment.

The app also auto-detects `D:\Projects Under Miniconda\Minor\Project\plant_disease_model.h5` and reads class names directly from `D:\Projects Under Miniconda\Minor\Project\plantvillage\` when that folder exists.

## Run the app

```powershell
cd "D:\Projects Under Miniconda\Minor"
C:\Users\dushy\miniconda3\python.exe app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## API

- `GET /api/model-info`: returns notebook analysis and current setup status
- `POST /api/predict`: accepts multipart form data with `image`

Supported image types:

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`

# EuroSAT Land-Use Classification (PyTorch CNN + Gemini)

A satellite-image classification project that uses a custom PyTorch
Convolutional Neural Network (CNN) to classify EuroSAT images into 10
land-use classes. A Gradio web interface lets users upload an image and
view the CNN prediction. Users can optionally request a second opinion
from Google Gemini.

## Project files

Place the following files in the same project folder:

-   `capstone_eurosat.ipynb` --- notebook containing dataset
    preparation, training, evaluation, and model export.
-   `app.py` --- Gradio application.
-   `satcnn_final.pt` --- trained CNN model weights exported by the
    notebook.
-   `classes.json` --- class names exported by the notebook.

## Dataset

The project uses the EuroSAT dataset from Sentinel-2 satellite imagery.
The notebook selects 1,000 images per class (10,000 images total) across
these 10 classes:

1.  AnnualCrop
2.  Forest
3.  HerbaceousVegetation
4.  Highway
5.  Industrial
6.  Pasture
7.  PermanentCrop
8.  Residential
9.  River
10. SeaLake

The notebook uses a stratified train/validation/test split and fixes the
random seed to `42`.

## Model and results

The project uses a custom CNN (SatCNN) with four convolutional blocks.
Each block includes convolution, batch normalization, ReLU activation,
and max pooling. The model also uses global average pooling and dropout.

Reported results: - Final held-out test accuracy: **91.73%** - Final
validation accuracy: **93.13%** - On the 20-image CNN-versus-Gemini
comparison: CNN **95%**, Gemini **75%**

The 20-image comparison is a small sample and should not be treated as a
broad benchmark.

## Setup

Use Python with the required packages installed. From a terminal in the
project folder, install the packages:

``` bash
pip install torch torchvision scikit-learn matplotlib seaborn pandas gradio google-genai
```

If you only want to run the CNN interface without Gemini, the Gemini
package and API key are not needed unless you select the Gemini option.

## Run the notebook

1.  Open `capstone_eurosat.ipynb` in Google Colab or a compatible
    Jupyter environment.
2.  Run the notebook cells to download and prepare EuroSAT, train and
    evaluate the CNN, and export:
    -   `satcnn_final.pt`
    -   `classes.json`
3.  Download both exported files and place them in the same folder as
    `app.py`.

## Run the Gradio application

Make sure `app.py`, `satcnn_final.pt`, and `classes.json` are in the
same folder, then run:

``` bash
python app.py
```

Open the local Gradio URL shown in the terminal. Upload a satellite
image patch to see the CNN's top class predictions.

## Optional: enable Google Gemini

The Gemini comparison is optional. Create your own Google Gemini API key
and set it as an environment variable named `GEMINI_API_KEY`.

Do not paste your API key into `app.py`, the notebook, or this README,
and do not commit it to GitHub.

On Windows PowerShell, set it for the current terminal session with:

``` powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
python app.py
```

On macOS or Linux:

``` bash
export GEMINI_API_KEY="YOUR_API_KEY"
python app.py
```

If no key is configured, use the CNN prediction option without enabling
Gemini.

## Repository

Project repository: https://github.com/ashishjddn-svg/eurosat?utm_source=chatgpt.com

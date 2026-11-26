# Phishing Email Detection Model

## Project overview
This beginner-friendly machine-learning project classifies the text of an email as
**phishing** or **safe**. It uses TF-IDF to convert text into numerical features
and Logistic Regression to make a prediction.

## Features
- Loads email text and labels from `emails.csv`
- Splits data into training and testing sets
- Trains a Scikit-learn machine-learning pipeline
- Prints accuracy and a classification report
- Saves a confusion matrix image
- Saves the trained model
- Predicts the class of a sample email

## Files
- `main.py` - Python program
- `emails.csv` - small sample dataset for demonstration
- `requirements.txt` - required Python libraries
- `confusion_matrix.png` - generated after running the program
- `phishing_model.joblib` - generated trained model

## Requirements
Python 3.9 or later is recommended.

## How to run
1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the program:

   ```bash
   python main.py
   ```

5. Check the terminal for accuracy, classification report, and sample prediction.
   The confusion matrix image and trained model will be created in the same folder.

## Important note
The included dataset is a small, hand-written demonstration dataset. Results on it
are only for learning and do not represent real-world phishing detection performance.
For a serious evaluation, use a larger, properly labelled dataset and test it on
emails that were not used during model development. Do not open suspicious links
or attachments; this project analyzes only the supplied text.

## Technologies
- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

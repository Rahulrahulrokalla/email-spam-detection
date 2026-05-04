"""
Email Spam Detection System
Flask backend with NLP preprocessing and Naive Bayes classification.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

app = Flask(__name__)

# ─── NLP Preprocessing ──────────────────────────────────────────────
def preprocess_text(text):
    """
    Apply NLP preprocessing:
    1. Convert to lowercase
    2. Remove punctuation
    3. Remove stopwords
    """
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove digits
    text = re.sub(r'\d+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)


# ─── Model Training ─────────────────────────────────────────────────
MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

def create_dataset():
    """Create a labeled spam dataset for training."""
    data = {
        'text': [
            # ── SPAM examples ──
            "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
            "WINNER!! You have been selected for a cash prize of $5000. Call now!",
            "Free entry to our weekly contest! Text WIN to 80085 to claim your prize!",
            "URGENT! Your mobile number has won a £2000 prize. Call 09061790121 NOW!",
            "You are a winner! Claim your free vacation package today!",
            "Dear Winner, your email has been selected for $10,000,000.00 USD",
            "Act now! Limited time offer - get 90% off all products!",
            "Make money fast! Work from home and earn $5000 per week!",
            "Click here to get a FREE iPhone 15 Pro Max! Limited stock!",
            "Your account has been compromised! Click this link immediately to verify!",
            "Buy cheap medications online! No prescription needed! Order now!",
            "Hot singles in your area are waiting to meet you! Click here!",
            "You've been pre-approved for a $50,000 loan! Apply now!",
            "Double your investment in 24 hours! Guaranteed returns!",
            "ATTENTION: Your computer has been infected! Download our antivirus now!",
            "Free Netflix premium account! Just enter your details here!",
            "Lose 30 pounds in 30 days! Miracle weight loss pill!",
            "Congratulations! You are our 1,000,000th visitor! Claim your prize!",
            "Earn $500 per day from home! No experience needed!",
            "EXCLUSIVE DEAL: Get rich quick with cryptocurrency trading!",
            "Your PayPal account has been limited. Click here to restore access.",
            "FREE! FREE! FREE! Win a brand new car! Enter now!",
            "Cheap Viagra and Cialis online. Discreet shipping. Order today!",
            "You have 48 hours to claim your inheritance of $4.5 million!",
            "WARNING: Your social security number has been suspended. Call us immediately!",
            "Get paid to take surveys online! Earn up to $75 per survey!",
            "Secret method revealed! Make $10,000 in one week!",
            "Your Amazon order #12345 has been cancelled. Click to resolve.",
            "CONGRATULATIONS! You qualify for government grant of $25,000!",
            "Binary options trading - 95% success rate guaranteed!",
            "Dear customer, your bank account needs immediate verification. Click below.",
            "Win a FREE Samsung Galaxy S24! Just complete this short survey!",
            "Unlimited income potential! Join our team today and start earning!",
            "FINAL WARNING: Your account will be closed in 24 hours unless you act now!",
            "Free trial of our premium service - no credit card required! Sign up now!",
            "You've inherited property worth $2.3 million from a distant relative!",
            "Discount pharmacy - save 80% on all prescriptions. No questions asked!",
            "BREAKING: You have an unclaimed tax refund of $3,247. Claim it now!",
            "Meet beautiful women tonight! Local singles are waiting!",
            "Exclusive invitation to our VIP crypto trading group. 500% returns!",

            # ── HAM (not spam) examples ──
            "Hey, are you coming to the meeting tomorrow at 10am?",
            "Can you pick up some groceries on your way home?",
            "The project deadline has been extended to next Friday.",
            "Happy birthday! Hope you have a wonderful day!",
            "Just checking in - how's the new job going?",
            "Let's catch up over coffee this weekend. Are you free Saturday?",
            "I've attached the quarterly report for your review.",
            "Thanks for helping me with the presentation yesterday!",
            "Don't forget - team lunch is at noon today at the Italian place.",
            "Could you send me the updated spreadsheet when you get a chance?",
            "The weather looks great this weekend. Want to go hiking?",
            "I'll be running 15 minutes late to dinner tonight.",
            "Great job on the project! The client was really impressed.",
            "Mom said she'll visit next month. Should we plan something special?",
            "Can you review my code changes before I push to main?",
            "I finished reading that book you recommended. It was excellent!",
            "Reminder: dentist appointment at 3pm on Wednesday.",
            "The kids had a great time at the park today. Wish you were there!",
            "Let me know when you're available for a quick call about the proposal.",
            "I've updated the shared document with the latest figures.",
            "Are we still meeting at the gym at 6am tomorrow?",
            "Just saw the news about the new office location. Exciting!",
            "Happy anniversary to you and Sarah! Wishing you both the best.",
            "I left my jacket at your place last night. Can I pick it up later?",
            "The plumber is coming between 2-4pm to fix the kitchen sink.",
            "Your package from the online store has been delivered to your door.",
            "I'm thinking of taking a Python course. Any recommendations?",
            "We need to schedule the parent-teacher conference this week.",
            "The team meeting notes have been shared in the drive folder.",
            "Thanks for the birthday gift! The book is exactly what I wanted.",
            "Can you water my plants while I'm away this weekend?",
            "I submitted the expense report. Let me know if anything is missing.",
            "How did your interview go today? I hope it went well!",
            "Dinner reservation is confirmed for 7pm at the steakhouse.",
            "The new software update fixed the bug we reported last week.",
            "Please remember to bring the signed permission slip for the field trip.",
            "I'll forward you the email with the conference details.",
            "Movie night at our place this Friday? I was thinking action or comedy.",
            "The quarterly sales numbers look really promising this quarter.",
            "Just wanted to say thanks for being such a great friend.",
        ],
        'label': (
            ['spam'] * 40 +
            ['ham'] * 40
        )
    }
    return pd.DataFrame(data)


def train_model():
    """Train the Naive Bayes model and save it to disk."""
    print("[*] Training the spam detection model...")

    df = create_dataset()

    # Preprocess text
    df['processed'] = df['text'].apply(preprocess_text)

    # Convert to numerical features with CountVectorizer
    vectorizer = CountVectorizer(max_features=3000)
    X = vectorizer.fit_transform(df['processed'])
    y = df['label']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Multinomial Naive Bayes
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    print(f"[OK] Model trained - Accuracy: {accuracy:.2%}")
    print(report)

    # Persist model and vectorizer
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

    return model, vectorizer


def load_model():
    """Load or train the model."""
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("[OK] Model loaded from disk.")
    else:
        model, vectorizer = train_model()
    return model, vectorizer


# Load model at startup
model, vectorizer = load_model()


# ─── Routes ──────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    email_text = data.get('text', '')

    if not email_text.strip():
        return jsonify({'error': 'Please enter some email text.'}), 400

    # Preprocess
    processed = preprocess_text(email_text)

    # Vectorize
    features = vectorizer.transform([processed])

    # Predict
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    spam_prob = float(probability[list(model.classes_).index('spam')])
    ham_prob = float(probability[list(model.classes_).index('ham')])

    return jsonify({
        'prediction': prediction,
        'confidence': round(max(spam_prob, ham_prob) * 100, 2),
        'spam_probability': round(spam_prob * 100, 2),
        'ham_probability': round(ham_prob * 100, 2),
        'processed_text': processed,
    })


@app.route('/retrain', methods=['POST'])
def retrain():
    """Re-train the model (e.g. after dataset updates)."""
    global model, vectorizer
    model, vectorizer = train_model()
    return jsonify({'message': 'Model retrained successfully!'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)

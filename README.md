# Spam-Email-Detection
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Sample dataset
data = {
    'message': [
        'Win a free lottery now',
        'Congratulations you won a prize',
        'Claim your free gift',
        'Get free money now',
        'Meeting scheduled for tomorrow',
        'Please submit your assignment',
        'How are you doing',
        'Your class starts at 9 AM',
        'Let us meet tomorrow',
        'Project submission is today'
    ],
    'label': [
        'spam', 'spam', 'spam', 'spam',
        'ham', 'ham', 'ham', 'ham', 'ham', 'ham'
    ]
}

df = pd.DataFrame(data)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'],
    test_size=0.2, random_state=42,
    stratify=df['label']
)

# Create and train model
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB()
)

model.fit(X_train, y_train)

# Predict user message
print("SPAM EMAIL DETECTION SYSTEM")

while True:
    message = input("\nEnter email message (or exit): ")

    if message.lower() == "exit":
        print("Thank you!")
        break

    prediction = model.predict([message])

    if prediction[0] == "spam":
        print("Result: Spam Email")
    else:
        print("Result: Not Spam Email")

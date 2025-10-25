import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier


df = pd.read_csv('Tweets.csv')
df.columns = df.columns.str.strip()  


vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text']).toarray()  

le = LabelEncoder()
y = le.fit_transform(df['airline_sentiment'])     


x_train, x_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df, test_size=0.25, random_state=42, stratify=y
)


sgd_model = SGDClassifier(loss='log_loss', max_iter=1000, random_state=42)
sgd_model.fit(x_train, y_train)


y_pred = sgd_model.predict(x_test)


print("\n--- Tweet Sentiment Prediction ---")
for tweet, actual, pred in zip(df_test['text'], y_test, y_pred):
    print(f"Tweet: {tweet}")
    print(f"Actual Sentiment: {le.inverse_transform([actual])[0]}")
    print(f"Predicted Sentiment: {le.inverse_transform([pred])[0]}")
    print("-------------------------------")


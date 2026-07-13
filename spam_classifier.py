# LINE 1-5: Libraries import
import pandas as pd
import re
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# LINE 6-7: NLTK download - first time mattum
nltk.download('stopwords')

# LINE 8-11: Load Dataset
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1','v2']]
df.columns = ['label','message']

# LINE 12-13: Convert label to 0 and 1
df['label'] = df['label'].map({'ham':0, 'spam':1})

# LINE 14-21: Text Preprocessing Function
ps = PorterStemmer()
def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text) # remove numbers/symbols
    text = text.lower() # lowercase
    words = text.split() # split words
    words = [ps.stem(word) for word in words if word not in stopwords.words('english')] # remove stopwords + stemming
    return ' '.join(words)

# LINE 22: Apply preprocessing to all messages
df['message'] = df['message'].apply(preprocess)

# LINE 23-25: Convert text to numbers using TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['message']).toarray()
y = df['label']

# LINE 26-28: Split data and Train Model
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=2)
model = MultinomialNB()
model.fit(X_train, y_train)

# LINE 29-32: Check Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Model Accuracy:", acc*100, "%")

# LINE 33-45: Streamlit UI
st.title("📧 Email Spam Classifier")
st.write("Enter a message and check if it's SPAM or HAM")

user_input = st.text_area("Enter Email/SMS Message here")

if st.button("Predict"):
    # Preprocess user input
    new_data = preprocess(user_input)
    # Convert to TF-IDF
    new_data_vector = tfidf.transform([new_data])
    # Predict
    result = model.predict(new_data_vector)

    if result[0]==1:
        st.error("❌ This is SPAM")
    else:
        st.success("✅ This is HAM - Safe Email")
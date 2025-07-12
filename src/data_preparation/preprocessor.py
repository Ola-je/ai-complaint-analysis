import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer



def complaint_per_product(df):
    return df["Product"].value_counts()

def plot_complaints_over_product(df):
    sns.countplot(data = df, y = "Product", order = df["Product"].value_counts().index)
    plt.title("Number of Complaints by Product")
    plt.xlabel("Number of Complaints")
    plt.ylabel("Product")
    plt.show()

def length_of_complaint_narrative(df):
    print('Non-empty narratives', df["Consumer complaint narrative"].notna().sum())
    print('Missing narratives', df["Consumer complaint narrative"].isna().sum())

    df = df.dropna(subset= ["Consumer complaint narrative"])
    word_counts = df["Consumer complaint narrative"].apply(lambda x: len(x))
    print('Missing narratives after cleaning', df["Consumer complaint narrative"].isna().sum())

    plt.figure(figsize=(10,6))
    sns.histplot(word_counts, bins = 30, kde = True)
    plt.title("Distribution of Complaint Narrative Lengths (Word Count)")
    plt.xlabel("Number of Words")
    plt.ylabel("Number of Complaints")
    plt.show()
    
    keep_values = [
    'credit card',
    'personal loan',
    'buy now',
    'pay later (bnpl)',
    'savings account',
    'money transfers'
]
    df['Product'] = df['Product'].str.lower()
    df = df[df['Product'].isin(keep_values)] 

    return df

import pandas as pd
import re
from nltk.sentiment import SentimentIntensityAnalyzer

print("Loading dataset...")

df = pd.read_csv(
    "data.csv",
    encoding="latin-1",
    names=["sentiment","id","date","query","user","text"]
)

df = df.sample(500000)

print("Analyzed", len(df), "posts")

# ---------------- SENTIMENT ----------------

sia = SentimentIntensityAnalyzer()

def sentiment(text):
    score = sia.polarity_scores(str(text))["compound"]
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    return "Neutral"

df["sentiment_label"] = df["text"].apply(sentiment)

print("\nSentiment breakdown:")
print(df["sentiment_label"].value_counts())

# ---------------- HASHTAGS ----------------

df["hashtags"] = df["text"].apply(
    lambda x: re.findall(r"#\w+", str(x).lower())
)

top_hashtags = (
    df["hashtags"]
    .explode()
    .value_counts()
    .head(10)
)

print("\nTop hashtags:")
print(top_hashtags)

# ---------------- TREND DETECTION ----------------

df["date"] = pd.to_datetime(df["date"], errors="coerce")

negative_df = df[df["sentiment_label"] == "Negative"]

hourly_negative = negative_df.groupby(
    negative_df["date"].dt.floor("h")
).size()

recent_negative = hourly_negative.tail(3).mean()
average_negative = hourly_negative.mean()

print("\nRecent negative avg:", recent_negative)
print("Historical negative avg:", average_negative)

spike_detected = recent_negative > average_negative * 2

# ---------------- INSIGHTS ----------------

insights = []

if spike_detected:
    insights.append("Negative sentiment spike detected – possible service or product issue")

problem_tags = (
    negative_df["hashtags"]
    .explode()
    .value_counts()
    .head(3)
)

if not problem_tags.empty:
    insights.append(f"Most associated hashtags: {list(problem_tags.index)}")

print("\nINSIGHTS:")
for i in insights:
    print("-", i)

# ---------------- SAVE ----------------

df.to_pickle("processed.pkl")

print("\nSaved processed.pkl successfully")

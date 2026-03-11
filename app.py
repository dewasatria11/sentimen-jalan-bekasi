import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from tqdm import tqdm

st.title("Analisis Sentimen Masyarakat Terhadap Jalan di Kota Bekasi")

# --- Load CSV lokal langsung ---
csv_file = "tiktok_comments_clean.csv" 
df = pd.read_csv(csv_file)
df["comment_clean"] = df["comment_clean"].astype(str)

st.subheader("Preview Dataset")
st.dataframe(df.head(10))

# --- Load IndoBERT sentiment model ---
model_name = "mdhugol/indonesia-bert-sentiment-classification"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer
)

st.subheader("Prediksi Sentiment")
tqdm.pandas()
df["sentiment"] = df["comment_clean"].progress_apply(lambda x: sentiment_analyzer(x)[0]["label"])

# Map label internal ke nama readable
label_map = {"LABEL_0":"Negative", "LABEL_1":"Neutral", "LABEL_2":"Positive"}
df["sentiment"] = df["sentiment"].map(label_map)

st.dataframe(df[["comment_clean","sentiment"]].head(10))

# --- Pie Chart ---
counts = df["sentiment"].value_counts()
fig1, ax1 = plt.subplots(figsize=(6,6))
ax1.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90)
ax1.set_title("Distribusi Sentiment Komentar")
st.pyplot(fig1)
plt.close(fig1)

# --- Wordcloud ---
text = " ".join(df["comment_clean"])
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
fig2, ax2 = plt.subplots(figsize=(12,6))
ax2.imshow(wordcloud, interpolation="bilinear")
ax2.axis("off")
ax2.set_title("Wordcloud Komentar Warga")
st.pyplot(fig2)
plt.close(fig2)

# --- Simpan CSV hasil sentiment ---
df.to_csv("tiktok_comments_sentiment_final.csv", index=False)
st.success("✅ Dataset sentiment siap: tiktok_comments_sentiment_final.csv")
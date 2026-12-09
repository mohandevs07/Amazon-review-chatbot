
"""
STEP 2 - Run:
uvicorn app:app --reload

Open:
http://127.0.0.1:8000
"""

import re
import requests
import chromadb

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# 1. CONFIGURATION
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = "chroma_db"
COLLECTION = "amazon_reviews"

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

TOP_K = 4
MAX_DISTANCE = 0.65

# 2. INITIALIZATION

app = FastAPI()

embedder = SentenceTransformer(EMBED_MODEL)

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION)

sentiment = SentimentIntensityAnalyzer()

# Conversation history
sessions = {}

# 3. CUSTOMER MESSAGE STRUCTURE

class ChatIn(BaseModel):
    session_id: str
    message: str


# 4. SENTIMENT ANALYSIS

def analyze_sentiment(message):

    score = sentiment.polarity_scores(message)["compound"]

    if score >= 0.05:
        return "positive", score
    elif score <= -0.05:
        return "negative", score

    return "neutral", score


# 5. RETRIEVE RELEVANT REVIEWS

def retrieve(query):

    if collection.count() == 0:
        return [], [], []

    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K
    )

    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    return documents, distances, metadatas


# 6. GENERATE ANSWER USING QWEN

def generate_answer(question, reviews, history):

    context = "\n".join(reviews)

    prompt = f"""
You are an intelligent Amazon product review assistant.

Answer the customer's question using ONLY the
customer reviews provided below.

Instructions:
1. Answer the question directly.
2. Summarize the opinions expressed in the reviews.
3. Mention positive and negative experiences when available.
4. Use simple and natural conversational language.
5. Do not invent product specifications or features.
6. If the reviews do not contain enough information,
   clearly mention that.

CUSTOMER REVIEWS:
{context}

CUSTOMER QUESTION:
{question}

Give a clear and helpful answer.
"""

    messages = [
        {
            "role": "system",
            "content": "You are a helpful product review assistant."
        }
    ]

    # Include previous conversation
    messages.extend(history[-6:])

    messages.append({
        "role": "user",
        "content": prompt
    })

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2}
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


# 7. MAIN CHAT FUNCTION

@app.post("/chat")
def chat(body: ChatIn):

    message = body.message.strip()

    if not message:
        return {
            "reply": "Please enter a message.",
            "mood": "neutral",
            "ended": False,
            "sources": [],
            "suggestions": [],
            "note": ""
        }

# Get or create customer session
    session = sessions.setdefault(
        body.session_id,
        {
            "history": [],
            "last_product": "",
            "last_negative": False,
            "ended": False
        }
    )

    if session["ended"]:
        return {
            "reply": "This conversation has ended. Please start a new chat.",
            "mood": "neutral",
            "ended": True,
            "sources": [],
            "suggestions": [],
            "note": ""
        }

    # Analyze sentiment
    mood, score = analyze_sentiment(message)

    # Detect human support requests
    wants_human = re.search(
        r"\b(human|agent|representative|customer support)\b",
        message,
        re.IGNORECASE
    )

    # Detect repeated negative sentiment
    frustrated = score <= -0.4 and session["last_negative"]
    
    session["last_negative"] = score <= -0.4

    if wants_human or frustrated:
        
        session["ended"] = True

        return {
            "reply": "Sorry about your experience. Your conversation "
                     "is being escalated to human support.",
            "mood": mood,
            "ended": True,
            "sources": [],
            "suggestions": [],
            "note": "Human support escalation"
        }

    # Remember previously discussed product
    query = message

    if session["last_product"] and re.search(
        r"\b(it|its|this|that|they|them)\b",
        message,
        re.IGNORECASE
    ):
        query = session["last_product"] + " " + message

    # Retrieve relevant reviews
    documents, distances, metadatas = retrieve(query)

    relevant = [
        (doc, distance, meta)
        for doc, distance, meta in zip(
            documents, distances, metadatas
        )
        if distance <= MAX_DISTANCE
    ]

    if not relevant:

        return {
            "reply": "Sorry, I couldn't find relevant information "
                     "in our product reviews.",
            "mood": mood,
            "ended": False,
            "sources": [],
            "suggestions": [],
            "note": "No relevant reviews found"
        }

    reviews = [item[0] for item in relevant]
    metadatas = [item[2] for item in relevant]

    # Generate answer using Qwen
    try:

        reply = generate_answer(
            query,
            reviews,
            session["history"]
        )

    except requests.RequestException as error:

        print("Ollama error:", error)

        return {
            "reply": "Unable to connect to Ollama. "
                     "Please check whether the server is running.",
            "mood": mood,
            "ended": False,
            "sources": [],
            "suggestions": [],
            "note": "LLM connection error"
        }

    # Update conversation memory
    session["history"].append({
        "role": "user",
        "content": message
    })

    session["history"].append({
        "role": "assistant",
        "content": reply
    })

    # Remember the product
    session["last_product"] = metadatas[0].get("product", "")
    # Prepare source reviews
    sources = []

    for review, meta in zip(reviews, metadatas):

        sources.append({
            "product": meta.get("product", "Unknown"),
            "rating": meta.get("rating", "NA"),
            "text": review.split("Review:", 1)[-1].strip()
        })

    return {
        "reply": reply,
        "mood": mood,
        "ended": False,
        "sources": sources,
        "suggestions": [],
        "note": f"Based on {len(sources)} reviews"
    }


# 8. DATASET INFORMATION AND DEFAULT QUESTIONS

@app.get("/info")
def info():

    return {
        "products": 62,
        "suggestions": [
            "What do customers say about Amazon Kindle?",
            "What do customers say about Amazon Fire TV?",
            "What do customers say about Amazon Tap?"
        ]
    }


# 9. LOAD CHATBOT FRONTEND

@app.get("/", response_class=HTMLResponse)
def home():

    with open("index.html", encoding="utf-8") as file:
        return file.read()

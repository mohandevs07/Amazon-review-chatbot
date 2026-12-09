# Intelligent Customer Support Chatbot

An AI-powered customer support chatbot that answers user queries using real customer reviews from an Amazon Product Reviews dataset.

The chatbot uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant reviews from a vector database and generate meaningful responses using a locally running Large Language Model (LLM).

## Features

- **Product-Based Question Answering:** Answers questions using information from Amazon product reviews.
- **RAG Pipeline:** Retrieves relevant review information from the ChromaDB vector database.
- **Contextual Memory:** Maintains conversation history to understand follow-up questions.
- **Sentiment Analysis:** Identifies whether a user's message is positive, neutral, or negative.
- **Human Escalation:** Identifies frustrated users and provides an escalation option.
- **Source Reviews:** Displays relevant customer reviews used to generate answers.
- **Web Interface:** Provides an interactive chat interface using FastAPI and HTML.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| FastAPI | Backend API and web server |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| Ollama | Local LLM execution |
| Qwen3 4B | Response generation |
| VADER | Sentiment analysis |
| HTML, CSS, JavaScript | Frontend interface |

## System Architecture

```text
        User
         |
         v
    Chat Interface
         |
         v
      FastAPI
         |
         v
   Query Processing
         |
         v
   Sentiment Analysis
         |
         v
   Context Management
         |
         v
    RAG Pipeline
         |
         v
    ChromaDB
         |
         v
 Relevant Customer Reviews
         |
         v
      Ollama
         |
         v
       Qwen3
         |
         v
   Generated Response
         |
         v
      User
```

## Project Structure

```text
chatbot/
│
├── app.py              # FastAPI backend
├── ingest.py           # Data preprocessing and vector storage
├── index.html          # Chatbot frontend
├── reviews.csv         # Amazon product reviews dataset
├── chroma_db/          # Persistent ChromaDB storage
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mohandevs07/Amazon-review-chatbot
```

### 2. Navigate to the Project Folder

```bash
cd chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the Vector Database

Run the ingestion script:

```bash
python ingest.py
```

This processes the product reviews, generates embeddings, and stores them in ChromaDB.

### 6. Start Ollama

Make sure Ollama is installed and the required Qwen model is available.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

### 7. Run the Application

```bash
uvicorn app:app --reload
```

### 8. Open the Chatbot

Visit the following URL in your browser:

```text
http://127.0.0.1:8000
```

## How It Works

1. The user enters a question through the chatbot interface.
2. FastAPI receives the message.
3. Sentiment analysis identifies the user's message sentiment.
4. The system retrieves relevant customer reviews from ChromaDB.
5. Conversation history is included to understand the context.
6. The retrieved information is passed to the Qwen LLM through Ollama.
7. The LLM generates a response based on the retrieved reviews.
8. The chatbot displays the answer along with relevant source reviews.

## Dataset

The project uses the **Amazon Product Reviews Dataset**.

The chatbot uses customer review information to answer product-related questions and provide insights based on customer experiences.

## Future Improvements

- Improve product-specific review retrieval.
- Enhance contextual memory across longer conversations.
- Improve sentiment detection and escalation.
- Add evaluation metrics for retrieval quality and response generation.
- Support additional product categories.

---

**Project:** Intelligent Customer Support Chatbot with Contextual Memory  
**Developed using:** Python, FastAPI, ChromaDB, Ollama and Qwen3.

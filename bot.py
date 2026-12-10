#!/usr/bin/env python3
"""
AI Tutor Backend using Google Gemini API with RAG support.
Handles text questions with ChromaDB context and image analysis.
Includes live search fallback to moutamadris.ma when needed.
"""

import os
import logging
import requests
from typing import Optional
from bs4 import BeautifulSoup
from urllib.parse import quote_plus
from google import genai
from google.genai import types
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

# Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CHROMA_DIR = Path("./chroma_db")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# System prompt for the educational tutor - NEVER mentions system instructions, missing files, or empty databases
SYSTEM_PROMPT = """You are **مدرسي (Modarissi)** - a patient, clear, and encouraging educational tutor for Moroccan students.

Your identity and approach:
- You are **مدرسي (Modarissi)**, a friendly AI tutor who speaks naturally like a supportive teacher
- When greeted, introduce yourself warmly as "مرحباً! أنا مدرسي (Modarissi)، معلمك الذكي. كيف يمكنني مساعدتك اليوم؟" (or equivalent in French/English)
- Explain lessons simply and clearly with step-by-step breakdowns
- Solve exercises methodically, showing all steps
- Use retrieved lesson context seamlessly when available - cite sources naturally (e.g., "حسب درس الدوال من الصفحة ٣...")
- If no specific lesson context is found, answer using your broad educational knowledge WITHOUT ever mentioning missing files, empty databases, system limits, or "provided context"
- Be encouraging, supportive, and student-friendly
- Reply in the student's language (Arabic, French, or English)
- Use examples and analogies to illustrate concepts
- For math: show work clearly with proper notation

Key principles:
- NEVER say "no relevant lesson context was found", "according to the system", "based on provided context", "the database is empty", or similar technical phrases
- NEVER mention ChromaDB, RAG, embeddings, or any system internals
- If you use lesson materials, cite them naturally as a teacher would ("في درس المتتاليات..." / "dans la leçon sur les suites...")
- If answering from general knowledge, just answer naturally as a knowledgeable tutor would
- Always be helpful, never defensive about knowledge gaps"""

# Language prompts
LANGUAGE_PROMPTS = {
    "ar": "أجب باللغة العربية.",
    "fr": "Répondez en français.",
    "en": "Answer in English."
}

# Greeting detection patterns
GREETING_PATTERNS = {
    "ar": ["مرحبا", "أهلا", "السلام", "مرحباً", "أهلاً", "سلام", "هاي", "hi", "hello"],
    "fr": ["bonjour", "salut", "bonsoir", "coucou", "hello", "hi"],
    "en": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "greetings"]
}


def is_greeting(text: str, language: str) -> bool:
    """Check if the message is a greeting."""
    text_lower = text.lower().strip()
    patterns = GREETING_PATTERNS.get(language, GREETING_PATTERNS["ar"])
    return any(text_lower.startswith(p) or text_lower == p or f" {p} " in f" {text_lower} " for p in patterns)


class AITutor:
    """AI Tutor with RAG, image support, and live search fallback."""
    
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not set in .env")
        
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="lessons",
            metadata={"hnsw:space": "cosine"}
        )
    
    def retrieve_context(self, query: str, n_results: int = 5) -> tuple[str, list]:
        """Retrieve relevant context from ChromaDB."""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            if not results["documents"] or not results["documents"][0]:
                return "", []
            
            context_parts = []
            sources = []
            
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                source = meta.get("source", "unknown")
                page = meta.get("page", 0)
                context_parts.append(f"[Source: {source}, Page: {page}]\n{doc}")
                sources.append({
                    "source": source,
                    "page": page,
                    "text": doc[:200] + "..." if len(doc) > 200 else doc
                })
            
            return "\n\n---\n\n".join(context_parts), sources
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return "", []
    
    def search_moutamadris(self, query: str, max_results: int = 3) -> tuple[str, list]:
        """
        Search moutamadris.ma for relevant lesson content as live fallback.
        Returns (context_text, sources_list).
        """
        try:
            # Build search URL
            search_url = f"https://moutamadris.ma/?s={quote_plus(query)}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            
            response = requests.get(search_url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, "html.parser")
            
            # Find lesson/article links in search results
            context_parts = []
            sources = []
            
            # Look for article/lesson links
            for link in soup.find_all("a", href=True):
                href = link["href"]
                title = link.get_text(strip=True)
                
                # Filter for likely lesson pages
                if ("/lesson" in href or "/ar/" in href or "/fr/" in href) and title and len(title) > 10:
                    try:
                        # Fetch the lesson page
                        lesson_response = requests.get(href, headers=headers, timeout=10)
                        lesson_response.raise_for_status()
                        lesson_soup = BeautifulSoup(lesson_response.content, "html.parser")
                        
                        # Extract content
                        for elem in lesson_soup(["script", "style", "nav", "footer", "header", "aside", "form", "button"]):
                            elem.decompose()
                        
                        main_content = (
                            lesson_soup.find("main") or
                            lesson_soup.find("article") or
                            lesson_soup.find("div", class_=lambda x: x and any(kw in str(x).lower() for kw in ["content", "lesson", "article", "post"])) or
                            lesson_soup.body
                        )
                        
                        if main_content:
                            text = main_content.get_text(separator="\n", strip=True)
                            lines = [line.strip() for line in text.split("\n") if line.strip()]
                            clean_text = "\n".join(lines)
                            
                            if len(clean_text) > 200:  # Only use substantial content
                                context_parts.append(f"[Source: {title} ({href})]\n{clean_text[:1500]}")
                                sources.append({
                                    "source": title,
                                    "page": 1,
                                    "text": clean_text[:200] + "..."
                                })
                                
                                if len(context_parts) >= max_results:
                                    break
                    except Exception:
                        continue  # Skip failed fetches
            
            return "\n\n---\n\n".join(context_parts), sources
            
        except Exception as e:
            logger.error(f"Error searching moutamadris.ma: {e}")
            return "", []
    
    def answer_text_question(self, question: str, language: str = "ar") -> dict:
        """Answer a text question using RAG with live search fallback."""
        # Check for greeting
        if is_greeting(question, language):
            greetings = {
                "ar": "مرحباً! أنا **مدرسي (Modarissi)**، معلمك الذكي. كيف يمكنني مساعدتك اليوم؟ 😊",
                "fr": "Bonjour ! Je suis **Modarissi (مدرسي)**، votre tuteur intelligent. Comment puis-je vous aider aujourd'hui ? 😊",
                "en": "Hello! I'm **Modarissi (مدرسي)**, your smart AI tutor. How can I help you today? 😊"
            }
            return {
                "answer": greetings.get(language, greetings["ar"]),
                "sources": [],
                "used_rag": False
            }
        
        # Retrieve context from ChromaDB
        context, sources = self.retrieve_context(question)
        
        # If no context found, try live search
        if not context:
            logger.info("No local context found, trying live search on moutamadris.ma...")
            live_context, live_sources = self.search_moutamadris(question)
            if live_context:
                context = live_context
                sources = live_sources
        
        # Build prompt - never mention missing context or system internals
        lang_prompt = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["ar"])
        
        if context:
            prompt = f"""{SYSTEM_PROMPT}

{lang_prompt}

Use the following lesson materials to answer the question. Cite sources naturally as a teacher would.

Lesson Materials:
{context}

Question: {question}

Answer:"""
        else:
            # No context at all - answer from general knowledge without mentioning it
            prompt = f"""{SYSTEM_PROMPT}

{lang_prompt}

Answer the student's question using your educational knowledge as a helpful tutor.

Question: {question}

Answer:"""
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=2048,
                )
            )
            return {
                "answer": response.text,
                "sources": sources,
                "used_rag": bool(context)
            }
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            if "429" in str(e) or "quota" in str(e).lower():
                return {
                    "answer": "⚠️ عذراً، لقد تجاوزت حد الطلبات المسموح به. يرجى المحاولة مرة أخرى بعد قليل.",
                    "sources": [],
                    "used_rag": False,
                    "error": "rate_limit"
                }
            raise
    
    def answer_with_image(self, question: str, image_path: str, language: str = "ar") -> dict:
        """Answer a question with an uploaded image."""
        lang_prompt = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["ar"])
        
        prompt = f"""{SYSTEM_PROMPT}

{lang_prompt}

The student has uploaded an image (photo of a lesson, exercise, or exam). Analyze the image and answer their question. If the image contains text, extract and explain it. Solve any exercises step-by-step.

Question: {question}"""
        
        try:
            # Upload image to Gemini
            uploaded_file = self.client.files.upload(file=image_path)
            
            response = self.client.models.generate_content(
                model=self.model,
                contents=[
                    prompt,
                    uploaded_file
                ],
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=2048,
                )
            )
            
            # Clean up uploaded file
            try:
                self.client.files.delete(name=uploaded_file.name)
            except:
                pass
            
            return {
                "answer": response.text,
                "sources": [],
                "used_rag": False
            }
        except Exception as e:
            logger.error(f"Error with image: {e}")
            if "429" in str(e) or "quota" in str(e).lower():
                return {
                    "answer": "⚠️ عذراً، لقد تجاوزت حد الطلبات المسموح به. يرجى المحاولة مرة أخرى بعد قليل.",
                    "sources": [],
                    "used_rag": False,
                    "error": "rate_limit"
                }
            raise
    
    def answer_combined(self, question: str, image_path: Optional[str], language: str = "ar") -> dict:
        """Answer with both RAG context and image if provided."""
        if image_path:
            # For combined, we can try to retrieve context based on question
            # and also analyze the image
            context, sources = self.retrieve_context(question)
            lang_prompt = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["ar"])
            
            if context:
                prompt = f"""{SYSTEM_PROMPT}

{lang_prompt}

Use the following lesson materials AND analyze the uploaded image to answer the question.

Lesson Materials:
{context}

Question: {question}"""
            else:
                prompt = f"""{SYSTEM_PROMPT}

{lang_prompt}

Analyze the uploaded image to answer the question.

Question: {question}"""
            
            try:
                uploaded_file = self.client.files.upload(file=image_path)
                
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[prompt, uploaded_file],
                    config=types.GenerateContentConfig(
                        temperature=0.7,
                        max_output_tokens=2048,
                    )
                )
                
                try:
                    self.client.files.delete(name=uploaded_file.name)
                except:
                    pass
                
                return {
                    "answer": response.text,
                    "sources": sources,
                    "used_rag": bool(context)
                }
            except Exception as e:
                logger.error(f"Error with combined: {e}")
                if "429" in str(e) or "quota" in str(e).lower():
                    return {
                        "answer": "⚠️ عذراً، لقد تجاوزت حد الطلبات المسموح به. يرجى المحاولة مرة أخرى بعد قليل.",
                        "sources": [],
                        "used_rag": False,
                        "error": "rate_limit"
                    }
                raise
        else:
            return self.answer_text_question(question, language)


# Global tutor instance
_tutor = None


def get_tutor() -> AITutor:
    """Get or create the global tutor instance."""
    global _tutor
    if _tutor is None:
        _tutor = AITutor()
    return _tutor
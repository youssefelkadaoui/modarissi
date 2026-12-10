#!/usr/bin/env python3
"""
Polite Scraper & PDF Extractor for moutamadris.ma educational content.
Reads TARGET_URL from .env (supports comma-separated URLs), extracts lessons and PDFs, stores in ChromaDB.
"""

import os
import time
import logging
import requests
from pathlib import Path
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import fitz  # pymupdf
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
# Supports comma-separated URLs. Default: a general Moroccan curriculum page.
TARGET_URLS = os.getenv("TARGET_URL", "https://moutamadris.ma/ar/").split(",")
MAX_PDFS = int(os.getenv("MAX_PDFS", "15"))
LESSONS_DIR = Path("./lessons")
CHROMA_DIR = Path("./chroma_db")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
REQUEST_DELAY = 1.5  # seconds between requests
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.__name__


def setup_directories():
    """Create necessary directories."""
    LESSONS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def get_chroma_client():
    """Initialize and return ChromaDB client."""
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False)
    )


def get_or_create_collection(client):
    """Get or create the lessons collection."""
    return client.get_or_create_collection(
        name="lessons",
        metadata={"hnsw:space": "cosine"}
    )


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Try to break at a sentence boundary
        if end < len(text):
            # Look for sentence endings
            for i in range(end, max(start + chunk_size // 2, end - 100), -1):
                if text[i] in '.!?।\n':
                    end = i + 1
                    break
        chunks.append(text[start:end].strip())
        start = end - overlap
        if start >= len(text):
            break
    return [c for c in chunks if c]


def fetch_page(url: str) -> requests.Response:
    """Fetch a page with polite delay and realistic headers."""
    time.sleep(REQUEST_DELAY)
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    return response


def extract_lesson_text(soup: BeautifulSoup, url: str) -> str:
    """Extract clean lesson text from the page."""
    # Remove script, style, nav, footer, header elements
    for elem in soup(["script", "style", "nav", "footer", "header", "aside", "form", "button"]):
        elem.decompose()
    
    # Try to find main content area
    main_content = (
        soup.find("main") or
        soup.find("article") or
        soup.find("div", class_=lambda x: x and any(kw in str(x).lower() for kw in ["content", "lesson", "article", "post"])) or
        soup.find("div", id=lambda x: x and any(kw in str(x).lower() for kw in ["content", "lesson", "article", "post"])) or
        soup.body
    )
    
    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)
    
    # Clean up excessive whitespace
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return "\n".join(lines)


def find_pdf_links(soup: BeautifulSoup, base_url: str) -> list:
    """Find all PDF links on the page."""
    pdf_links = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if href.lower().endswith(".pdf"):
            full_url = urljoin(base_url, href)
            pdf_links.append(full_url)
    return list(set(pdf_links))  # deduplicate


def download_pdf(url: str, dest_dir: Path) -> Path | None:
    """Download a PDF file."""
    try:
        response = fetch_page(url)
        filename = urlparse(url).path.split("/")[-1]
        if not filename or not filename.endswith(".pdf"):
            filename = f"lesson_{int(time.time())}.pdf"
        
        dest_path = dest_dir / filename
        # Avoid overwriting
        counter = 1
        while dest_path.exists():
            stem = dest_path.stem
            dest_path = dest_dir / f"{stem}_{counter}.pdf"
            counter += 1
        
        dest_path.write_bytes(response.content)
        logger.info(f"Downloaded PDF: {dest_path.name} ({len(response.content)} bytes)")
        return dest_path
    except Exception as e:
        logger.error(f"Failed to download PDF from {url}: {e}")
        return None


def extract_pdf_text(pdf_path: Path) -> list:
    """Extract text from PDF with page metadata using PyMuPDF."""
    results = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            
            # Check if page appears to be scanned/image-only
            if not text.strip():
                # Check for images on the page
                images = page.get_images(full=True)
                if images:
                    logger.warning(f"Page {page_num + 1} of {pdf_path.name} appears to be scanned/image-only (no extractable text)")
                text = f"[Page {page_num + 1}: No extractable text - likely scanned/image-only]"
            
            results.append({
                "text": text.strip(),
                "page": page_num + 1,
                "source": pdf_path.name
            })
        doc.close()
    except Exception as e:
        logger.error(f"Failed to extract text from {pdf_path}: {e}")
    return results


def process_text_file(file_path: Path) -> list:
    """Process a text/markdown file."""
    try:
        content = file_path.read_text(encoding="utf-8")
        return [{
            "text": content,
            "page": 1,
            "source": file_path.name
        }]
    except Exception as e:
        logger.error(f"Failed to read {file_path}: {e}")
        return []


def store_in_chromadb(collection, documents: list):
    """Store documents in ChromaDB with metadata."""
    if not documents:
        return
    
    ids = []
    texts = []
    metadatas = []
    
    for doc in documents:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc['source']}_p{doc['page']}_c{i}"
            ids.append(chunk_id)
            texts.append(chunk)
            metadatas.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk": i
            })
    
    # Add in batches
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i+batch_size]
        batch_texts = texts[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metadatas
        )
    logger.info(f"Stored {len(ids)} chunks in ChromaDB")


def scrape_url(target_url: str, collection):
    """Scrape a single URL and store in ChromaDB."""
    logger.info(f"Fetching target URL: {target_url}")
    response = fetch_page(target_url)
    soup = BeautifulSoup(response.content, "html.parser")
    
    # Extract lesson text
    lesson_text = extract_lesson_text(soup, target_url)
    if lesson_text:
        logger.info(f"Extracted lesson text ({len(lesson_text)} chars)")
        store_in_chromadb(collection, [{
            "text": lesson_text,
            "page": 1,
            "source": f"web_page_{urlparse(target_url).netloc}"
        }])
    
    # Find and download PDFs
    pdf_links = find_pdf_links(soup, target_url)
    logger.info(f"Found {len(pdf_links)} PDF links")
    
    downloaded = 0
    for pdf_url in pdf_links[:MAX_PDFS]:
        if downloaded >= MAX_PDFS:
            break
        pdf_path = download_pdf(pdf_url, LESSONS_DIR)
        if pdf_path:
            downloaded += 1
            # Extract and store PDF text
            pdf_docs = extract_pdf_text(pdf_path)
            store_in_chromadb(collection, pdf_docs)


def main():
    """Main scraper function."""
    logger.info("Starting scraper...")
    
    # Clean up URLs
    urls = [url.strip() for url in TARGET_URLS if url.strip()]
    if not urls:
        logger.error("TARGET_URL not set in .env file")
        return
    
    setup_directories()
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    
    # Check if already scraped
    existing_count = collection.count()
    if existing_count > 0:
        logger.info(f"ChromaDB already has {existing_count} chunks. Skipping scrape. Delete ./chroma_db to re-scrape.")
        return
    
    try:
        # Scrape each URL
        for target_url in urls:
            scrape_url(target_url, collection)
        
        # Process any local files in lessons directory
        for ext in [".pdf", ".txt", ".md"]:
            for file_path in LESSONS_DIR.glob(f"*{ext}"):
                # Skip already processed PDFs (they have source filename matching)
                if ext == ".pdf":
                    # Check if already in DB
                    results = collection.get(where={"source": file_path.name}, limit=1)
                    if results["ids"]:
                        logger.info(f"Skipping already processed: {file_path.name}")
                        continue
                
                if ext == ".pdf":
                    docs = extract_pdf_text(file_path)
                else:
                    docs = process_text_file(file_path)
                store_in_chromadb(collection, docs)
        
        final_count = collection.count()
        logger.info(f"Scraping complete. Total chunks in ChromaDB: {final_count}")
        
    except Exception as e:
        logger.error(f"Scraper failed: {e}")
        raise


if __name__ == "__main__":
    main()
# مدرسي (Modarissi) - AI Educational Tutor

A modern, GitHub-ready Python web application for an educational AI tutor using Google Gemini API with RAG (Retrieval-Augmented Generation) from lessons and PDFs, plus image support for photos of lessons/exams.

## Features

- 🤖 **AI Tutor** powered by Google Gemini (text + vision) - branded as **مدرسي (Modarissi)**
- 📚 **RAG System** - Retrieves relevant context from scraped lessons & PDFs using ChromaDB
- 🔍 **Live Search Fallback** - Automatically searches `moutamadris.ma` when local knowledge base has no match
- 🖼️ **Image Support** - Upload photos of lessons, exercises, or exams for analysis
- 🌐 **Multilingual UI** - Arabic (RTL), French, English with language switcher
- 🌙 **Dark/Light Theme** - Persisted in localStorage, respects system preference
- 🎨 **Modern Student-Friendly UI** - Clean typography (Cairo/Inter), subtle gradients, smooth animations
- 🚀 **Quick Start Cards** - One-click suggestions: Explain a lesson, Solve an exercise, Exam prep
- 📄 **PDF Processing** - Downloads and extracts text from PDFs with page metadata
- 🕷️ **Polite Scraper** - Respects rate limits, realistic User-Agent, configurable delays
- 💬 **Natural Conversations** - Never mentions system internals, introduces as "مدرسي" on greeting

## Project Structure

```
modarissi/
├── scraper.py          # Polite scraper & PDF extractor (multi-URL support)
├── bot.py              # AI Tutor backend with Gemini + RAG + live search
├── server.py           # FastAPI server (GET /, POST /api/chat)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Git ignore rules
├── README.md           # This file
├── lessons/            # Downloaded PDFs & local files (gitignored)
├── chroma_db/          # ChromaDB vector database (gitignored)
└── static/
    └── index.html      # Modern web UI
```

## Quick Start (Linux/macOS)

### 1. Clone & Setup

```bash
# Navigate to project directory
cd modarissi

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env with your values
nano .env
```

Required `.env` values:
- `GEMINI_API_KEY` - Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
- `TARGET_URL` - One or more comma-separated lesson pages on moutamadris.ma (e.g., `https://moutamadris.ma/ar/lessons/math/1-bac/,https://moutamadris.ma/ar/lessons/physics/1-bac/`)
- `GEMINI_MODEL` - Optional, defaults to `gemini-3.5-flash-lite`
- `MAX_PDFS` - Optional, defaults to `15` per URL

### 3. Scrape Lessons

```bash
# Run the scraper to populate ChromaDB
python scraper.py
```

This will:
- Fetch all target URLs
- Extract lesson text from each
- Download up to 15 PDFs per URL to `./lessons/`
- Extract text from all PDFs (with page metadata)
- Store everything in `./chroma_db/`

### 4. Start the Server

```bash
# Development mode with auto-reload
uvicorn server:app --reload

# Or production mode
uvicorn server:app --host 0.0.0.0 --port 8000
```

### 5. Open the UI

Visit **http://localhost:8000** in your browser.

## Usage

1. **Ask questions** in Arabic, French, or English
2. **Upload images** - Click the image button or drag & drop photos of lessons/exams
3. **Switch languages** - Use the top-right dropdown (updates UI direction automatically)
4. **Toggle theme** - Click the sun/moon icon in the top bar
5. **Quick start** - Click suggestion cards on the welcome screen
6. **View sources** - Answers using RAG show source citations (lesson/PDF + page)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI |
| POST | `/api/chat` | Chat with tutor (multipart/form-data) |
| GET | `/api/health` | Health check |

### Chat Request

```bash
curl -X POST http://localhost:8000/api/chat \
  -F "message=اشرح لي درس الدوال" \
  -F "language=ar" \
  -F "image=@exam_photo.jpg"
```

**Parameters:**
- `message` (string, required) - User's question
- `language` (string, optional) - `ar`, `fr`, or `en` (default: `ar`)
- `image` (file, optional) - Image file (JPEG, PNG, WebP, GIF)

### Chat Response

```json
{
  "answer": "إجابة المعلم...",
  "sources": [
    {"source": "lesson_math.pdf", "page": 3, "text": "مقتطف من الدرس..."}
  ],
  "used_rag": true,
  "error": null
}
```

## How It Works

### Scraper (`scraper.py`)
- Accepts comma-separated URLs in `TARGET_URL`
- Polite scraping with 1.5s delay and realistic User-Agent
- Downloads PDFs (max 15 per URL) to `./lessons/`
- Extracts text with PyMuPDF including page numbers
- Warns if pages appear scanned/image-only
- Stores chunked text in persistent ChromaDB (`./chroma_db/`)

### AI Tutor (`bot.py`)
- Uses `google-genai` SDK with configurable model
- **RAG First**: Queries ChromaDB for relevant context
- **Live Fallback**: If no local match, searches `moutamadris.ma/?s=<query>` for fresh content
- **Natural Responses**: Never mentions system internals, missing files, or "empty database"
- **Greeting Detection**: Introduces as "مدرسي (Modarissi)" when greeted
- **Image Analysis**: Upload photos for OCR + explanation + step-by-step solving
- **Rate Limit Handling**: Graceful 429/quota error messages

### Web UI (`static/index.html`)
- **Arabic-first RTL** with full RTL/LTR switching
- **Cairo font** for Arabic, **Inter** for Latin scripts
- **Dark/Light theme** with smooth transitions, persisted in localStorage
- **Modern chat bubbles** with markdown, KaTeX math, syntax highlighting
- **Quick-start cards**: Explain lesson, Solve exercise, Exam prep
- **Image upload** with drag-drop, thumbnail preview, remove button
- **Typing indicator** with animated dots
- **Source citations** under answers when RAG used
- **Fixed footer** with developer contact link

## Deployment Notes

- Set `GEMINI_API_KEY` as environment variable in production
- Use a process manager (systemd, supervisor) or Docker
- Run behind a reverse proxy (nginx) with HTTPS
- ChromaDB persists data in `./chroma_db/` - backup this directory
- `lessons/` contains downloaded PDFs - can be large

## Troubleshooting

### "GEMINI_API_KEY not set"
Make sure `.env` exists and contains your API key.

### "TARGET_URL not set"
Add one or more comma-separated lesson page URLs from moutamadris.ma to `.env`.

### Rate limit errors (429)
The app handles 429 errors gracefully. Wait a moment and retry.

### No PDFs downloaded
- Check that `TARGET_URL` points to pages with PDF links
- Verify the page structure hasn't changed
- Check logs for download errors

### ChromaDB already has data
Delete `./chroma_db/` to force re-scraping:
```bash
rm -rf chroma_db && python scraper.py
```

### Live search not working
- The live search fetches from `moutamadris.ma/?s=<query>`
- Requires internet connectivity
- Falls back gracefully if the site is unreachable

## GitHub Push

```bash
git init
git add .
git commit -m "Initial commit: مدرسي (Modarissi) AI Educational Tutor"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/modarissi.git
git push -u origin main
```

## License

MIT License - Feel free to use and modify for educational purposes.

## Credits

- [Google Gemini API](https://ai.google.dev/)
- [ChromaDB](https://www.trychroma.com/)
- [PyMuPDF](https://pymupdf.readthedocs.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [KaTeX](https://katex.org/) & [Marked.js](https://marked.js.org/)
- [Cairo Font](https://fonts.google.com/specimen/Cairo) & [Inter Font](https://fonts.google.com/specimen/Inter)
- [FlagCDN](https://flagcdn.com/) for language flags

## Developer

**يوسف القاداوي** - [youssefelkadaoui.site](https://youssefelkadaoui.site)
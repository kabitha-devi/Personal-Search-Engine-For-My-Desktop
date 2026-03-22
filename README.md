# LocalFind AI

**LocalFind AI** is a smart, fully local file search engine for your desktop.

## Features
- **Lightning Fast Indexing**: Quickly scans your local directories and caches them.
- **AI Semantic Search**: Powered by `all-MiniLM-L6-v2`. Find files by what they *mean*, not just by their exact name!
- **Modern Adaptive UI**: A clean interface natively supporting both Light and Dark modes.
- **Native OS Integration**: Open any file or its containing folder natively right from the app interface.
- **100% Private**: No API keys required and no internet connection needed. Your files remain completely private on your machine.

## Installation

1. Clone this repository:
```bash
git clone https://github.com/kabitha-devi/Personal-Search-Engine-For-My-Desktop.git
cd Personal-Search-Engine-For-My-Desktop
```

2. Install the necessary Python dependencies:
```bash
pip install streamlit sentence-transformers faiss-cpu numpy
```

## Usage

1. Start the application by running:
```bash
streamlit run file_search_app.py
```
2. The app will open in your browser automatically at `http://localhost:8501`.
3. In the sidebar under **Scan Folders**, select a folder (like your Documents) to index and click **Scan Now**.
4. Click **Build AI Index** to unlock Semantic Search. *(Note: The model will be downloaded locally on your first run, requiring ~80MB).*
5. Toggle **AI Mode** and type your query to search semantically!

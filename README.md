# LangChain Demo Application

A basic LangChain application demonstrating core functionality with **Google Gemini**.

## Features

- Basic chat interactions with Google Gemini models
- Prompt template usage
- LLM chain examples
- Environment variable management

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   Create a `.env` file in the root directory:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   Get your key from: https://makersuite.google.com/app/apikey

3. **Run the application:**
   ```bash
   python app.py
   ```

## Requirements

- Python 3.8+
- Google Gemini API key
- Internet connection for API calls

## Project Structure

```
langChain_Demo/
├── app.py              # Main application with LangChain examples
├── requirements.txt    # Python dependencies
├── .cursorrules       # Cursor IDE rules for LangChain development
├── .gitignore         # Git ignore file
└── README.md          # This file
```

## Examples Included

1. **Basic Chat Example**: Simple conversation with Google Gemini chat models
2. **Prompt Template Example**: Using structured prompts with variables

## Supported Provider

- **Google Gemini**: gemini-2.0-flash (via `langchain-google-genai`)

This app uses Google Gemini which is fully compatible with LangChain!

## Cursor Rules

This project includes `.cursorrules` with best practices for:
- Code style and formatting
- LangChain-specific patterns
- Error handling
- Security practices
- Project structure guidelines

## License

MIT


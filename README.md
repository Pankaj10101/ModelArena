# ModelArena: Quick start

Full steps, screenshots and the API key guide are in **ModelArena_Project_Guide.pdf**.

1. Install Python 3.11 or newer (tick "Add Python to PATH").
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example`, rename the copy to `.env`, and paste your API keys (Gemini and Groq are free).
4. Start the app:
   ```
   python app.py
   ```
   Your browser opens. Pick the models, ask your questions, rate the answers.
5. Build the report from a saved results file:
   ```
   python arena.py --report results/YOUR_FILE.csv
   ```

Never share your `.env` file.

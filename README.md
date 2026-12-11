# skill-match-tool
Web app that compares a resume with a job description, extracts skills from both, and shows a match score with missing-skill recommendations. Built with Flask and scikit-learn.
# Skill Match

A simple web app that compares a resume with a job description. It finds the skills mentioned in both, shows which required skills your resume covers and which are missing, and gives an overall match score with suggestions.

## Features

- Upload a resume as PDF or TXT, or paste the text
- Detects skills from a built-in list, including common alternate spellings (for example, "React.js" counts as React)
- Overall match score that combines skill coverage with TF-IDF text similarity
- Lists matched, missing, and extra skills
- Recommendations for each missing skill
- Clean, responsive interface

## How it works

1. **Skill detection:** Each skill has a list of names and aliases. Patterns with word boundaries find them in the text, so "Java" doesn't match inside "JavaScript".
2. **Skill coverage:** The share of the job's required skills that appear in the resume.
3. **Text similarity:** TF-IDF vectors compared with cosine similarity, which rewards overlap in wording.
4. **Overall score:** `0.7 × skill coverage + 0.3 × text similarity`.

## Tech stack

- Python 3.10+
- Flask
- scikit-learn
- pdfplumber

## Getting started

```bash
git clone https://github.com/<your-username>/skill-match.git
cd skill-match

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Usage

1. Upload your resume (PDF or TXT), or paste its text.
2. Paste the job description.
3. Click **Analyze match**.

## Adding skills

Open `app.py` and add an entry to `SKILL_ALIASES`:

```python
"Kubernetes": ["K8s"],
```

The key is the name shown in results, and the list contains alternate spellings.

## Limitations

- Only skills in the built-in list are detected.
- Scanned PDFs without a text layer can't be read. Paste the text instead.
- The score measures keyword overlap. It doesn't assess project quality or experience depth.

## Roadmap

- Support for DOCX resumes
- Semantic matching with sentence embeddings
- Save past analyses

## License

MIT

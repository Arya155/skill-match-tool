import io
import re

from flask import Flask, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

SKILL_ALIASES = {
    "Python": [], "Java": [], "JavaScript": ["JS", "ES6"], "SQL": [], "C++": [],
    "React": ["React.js", "ReactJS"], "HTML": ["HTML5"], "CSS": ["CSS3"],
    "Node.js": ["NodeJS"], "Flask": [], "Django": [], "FastAPI": [],
    "REST API": ["REST", "RESTful"], "PostgreSQL": ["Postgres"], "MySQL": [],
    "MongoDB": [], "Git": [], "GitHub": [], "Docker": [], "Kubernetes": [],
    "AWS": [], "Pandas": [], "NumPy": [], "scikit-learn": ["sklearn"],
    "OpenCV": [], "NLP": ["Natural Language Processing"],
    "Machine Learning": ["ML"], "pytest": [], "Unit Testing": ["unit tests"],
    "Data Structures and Algorithms": ["DSA"],
    "Object-Oriented Programming": ["OOP"],
}


def _build_patterns():
    patterns = {}
    for name, aliases in SKILL_ALIASES.items():
        terms = sorted({name, *aliases}, key=len, reverse=True)
        body = "|".join(re.escape(t) for t in terms)
        # Lookarounds stop "Java" matching inside "JavaScript".
        patterns[name] = re.compile(rf"(?<![\w+#.])(?:{body})(?![\w+#])", re.IGNORECASE)
    return patterns


PATTERNS = _build_patterns()


def extract_skills(text):
    return {name for name, pattern in PATTERNS.items() if pattern.search(text or "")}


def analyze(resume_text, job_text):
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)

    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    extra = sorted(resume_skills - job_skills)

    coverage = len(matched) / len(job_skills) if job_skills else 0.0

    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([resume_text, job_text])
        similarity = float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except ValueError:
        similarity = 0.0

    overall = 0.7 * coverage + 0.3 * similarity

    return {
        "overall": round(overall * 100, 1),
        "coverage": round(coverage * 100, 1),
        "similarity": round(similarity * 100, 1),
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "tips": [f"Build a small project or course that uses {s}." for s in missing[:5]],
    }


def read_uploaded(file_storage):
    name = (file_storage.filename or "").lower()
    data = file_storage.read()
    if name.endswith(".pdf"):
        if pdfplumber is None:
            raise ValueError("PDF support is missing. Run: pip install pdfplumber")
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Upload a PDF or TXT file, or paste the text instead.")


TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Skill Match</title>
  <style>
    :root {
      --primary: #4f46e5;
      --primary-dark: #4338ca;
      --bg: #f5f7fb;
      --card: #ffffff;
      --text: #1f2937;
      --muted: #6b7280;
      --green: #059669;
      --green-bg: #d1fae5;
      --amber: #b45309;
      --amber-bg: #fef3c7;
      --gray-bg: #e5e7eb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      background: linear-gradient(135deg, #4f46e5, #7c3aed 60%, #db2777);
      color: #fff;
      padding: 2.5rem 1rem 4.5rem;
      text-align: center;
    }
    header h1 { margin: 0 0 .4rem; font-size: 2.2rem; letter-spacing: .5px; }
    header p { margin: 0; opacity: .9; }
    main {
      max-width: 880px;
      margin: -3rem auto 3rem;
      padding: 0 1rem;
    }
    .card {
      background: var(--card);
      border-radius: 16px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, .08);
      padding: 1.8rem;
      margin-bottom: 1.5rem;
    }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; }
    @media (max-width: 680px) { .grid { grid-template-columns: 1fr; } }
    label { display: block; font-weight: 600; margin-bottom: .5rem; }
    textarea, input[type=file] {
      width: 100%;
      border: 1px solid #d1d5db;
      border-radius: 10px;
      padding: .7rem;
      font-family: inherit;
      font-size: .95rem;
      background: #fafafa;
    }
    textarea { min-height: 170px; resize: vertical; }
    textarea:focus { outline: 2px solid var(--primary); border-color: transparent; background: #fff; }
    .hint { color: var(--muted); font-size: .85rem; margin: .4rem 0 0; }
    .actions { text-align: center; margin-top: 1rem; }
    button {
      background: linear-gradient(135deg, var(--primary), #7c3aed);
      color: #fff;
      border: none;
      border-radius: 999px;
      padding: .85rem 2.6rem;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 6px 18px rgba(79, 70, 229, .35);
      transition: transform .15s, box-shadow .15s;
    }
    button:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(79, 70, 229, .45); }
    .error {
      background: #fee2e2;
      color: #991b1b;
      padding: 1rem 1.2rem;
      border-radius: 12px;
      margin-bottom: 1.5rem;
    }
    .summary {
      display: flex;
      align-items: center;
      gap: 2rem;
      flex-wrap: wrap;
      justify-content: center;
    }
    .ring {
      width: 150px; height: 150px; border-radius: 50%;
      display: grid; place-items: center;
      background: conic-gradient(var(--primary) calc(var(--pct) * 1%), #e5e7eb 0);
      position: relative;
    }
    .ring::before {
      content: ""; position: absolute; inset: 14px;
      background: #fff; border-radius: 50%;
    }
    .ring span { position: relative; font-size: 1.9rem; font-weight: 700; color: var(--primary); }
    .stats { display: flex; gap: 1rem; flex-wrap: wrap; }
    .stat {
      background: var(--bg); border-radius: 12px;
      padding: 1rem 1.4rem; text-align: center; min-width: 140px;
    }
    .stat b { display: block; font-size: 1.4rem; color: var(--text); }
    .stat small { color: var(--muted); }
    h2 { margin: 0 0 1rem; font-size: 1.3rem; }
    h3 { margin: 1.5rem 0 .6rem; font-size: 1rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
    .tags { display: flex; flex-wrap: wrap; gap: .5rem; }
    .tag { padding: .35rem .85rem; border-radius: 999px; font-size: .9rem; font-weight: 500; }
    .matched { background: var(--green-bg); color: var(--green); }
    .missing { background: var(--amber-bg); color: var(--amber); }
    .extra { background: var(--gray-bg); color: #374151; }
    .empty { color: var(--muted); font-style: italic; }
    ul.tips { padding-left: 1.2rem; margin: 0; }
    ul.tips li { margin-bottom: .5rem; line-height: 1.5; }
    footer { text-align: center; color: var(--muted); font-size: .85rem; padding-bottom: 2rem; }
  </style>
</head>
<body>
  <header>
    <h1>Skill Match</h1>
    <p>See how well your resume fits a job description</p>
  </header>

  <main>
    {% if error %}<div class="error">{{ error }}</div>{% endif %}

    <form class="card" method="post" enctype="multipart/form-data">
      <div class="grid">
        <div>
          <label for="resume_file">Upload resume</label>
          <input type="file" id="resume_file" name="resume_file" accept=".pdf,.txt">
          <p class="hint">PDF or TXT, up to 2 MB</p>
          <label for="resume_text" style="margin-top:1rem">Or paste resume text</label>
          <textarea id="resume_text" name="resume_text" placeholder="Paste your resume here...">{{ resume_text }}</textarea>
        </div>
        <div>
          <label for="job_text">Job description</label>
          <textarea id="job_text" name="job_text" placeholder="Paste the job description here..." style="min-height:260px">{{ job_text }}</textarea>
        </div>
      </div>
      <div class="actions">
        <button type="submit">Analyze match</button>
      </div>
    </form>

    {% if result %}
    <section class="card">
      <h2>Your results</h2>
      <div class="summary">
        <div class="ring" style="--pct: {{ result.overall }}"><span>{{ result.overall }}%</span></div>
        <div class="stats">
          <div class="stat"><b>{{ result.coverage }}%</b><small>Skill coverage</small></div>
          <div class="stat"><b>{{ result.similarity }}%</b><small>Text similarity</small></div>
          <div class="stat"><b>{{ result.matched|length }}</b><small>Skills matched</small></div>
        </div>
      </div>

      <h3>Matched skills</h3>
      <div class="tags">
        {% for s in result.matched %}<span class="tag matched">{{ s }}</span>
        {% else %}<span class="empty">No matching skills found.</span>{% endfor %}
      </div>

      <h3>Missing skills</h3>
      <div class="tags">
        {% for s in result.missing %}<span class="tag missing">{{ s }}</span>
        {% else %}<span class="empty">None. Great match!</span>{% endfor %}
      </div>

      {% if result.tips %}
      <h3>Recommendations</h3>
      <ul class="tips">
        {% for t in result.tips %}<li>{{ t }}</li>{% endfor %}
      </ul>
      {% endif %}

      <h3>Other skills on your resume</h3>
      <div class="tags">
        {% for s in result.extra %}<span class="tag extra">{{ s }}</span>
        {% else %}<span class="empty">None.</span>{% endfor %}
      </div>
    </section>
    {% endif %}
  </main>

  <footer>Skill Match Platform</footer>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    resume_text = ""
    job_text = ""

    if request.method == "POST":
        job_text = request.form.get("job_text", "").strip()
        resume_text = request.form.get("resume_text", "").strip()

        upload = request.files.get("resume_file")
        if upload and upload.filename:
            try:
                resume_text = read_uploaded(upload).strip()
            except ValueError as exc:
                error = str(exc)

        if not error:
            if not resume_text or not job_text:
                error = "Please provide both a resume (upload or paste) and a job description."
            else:
                result = analyze(resume_text, job_text)

    return render_template_string(
        TEMPLATE, error=error, result=result, resume_text=resume_text, job_text=job_text
    )


if __name__ == "__main__":
    app.run(debug=True)
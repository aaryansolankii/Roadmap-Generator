import os
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
import pdfplumber
import docx
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
import re
from enum import Enum
import uuid
from fastapi import HTTPException

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
app = FastAPI()
os.makedirs("generated_pdfs", exist_ok=True)

MOCK_LINK = "https://mectora.com/student/practice/mock-interview"


class RoadmapResponse(BaseModel):
    roadmap_text: str
    pdf_download_url: str

class ExperienceLevel(str, Enum):
    fresher = "fresher"
    junior = "junior"
    mid = "mid"
    senior = "senior"
    lead = "lead"

def extract_title_with_llm(jd_text: str) -> str:
    prompt = f"""
    Extract ONLY the job title from the job description below.

    Rules:
    - Return only the clean job title.
    - Remove company name.
    - Remove location.
    - Remove employment type (Full-time, Contract, etc.).
    - Do not add extra words.
    - Output only plain text.

    JOB DESCRIPTION:
    {jd_text}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text.strip()

def extract_text_from_file(file: UploadFile) -> str:
    content = ""
    if file.filename.endswith(".pdf"):
        with pdfplumber.open(file.file) as pdf:
            for page in pdf.pages:
                content += page.extract_text() or ""
    elif file.filename.endswith(".docx"):
        doc = docx.Document(file.file)
        for para in doc.paragraphs:
            content += para.text + "\n"
    elif file.filename.endswith(".txt"):
        content = file.file.read().decode("utf-8")
    return content


def build_prompt_from_title(job_title: str, days: int, experience_level) -> str:
    return f"""
You are an expert interview preparation planner.

Job Title: "{job_title}"
Candidate Experience Level: "{experience_level.value}"

Adjust roadmap depth and complexity based on experience:

- fresher → strong fundamentals, basics, guided learning
- junior → fundamentals + applied practice
- mid → applied + problem solving + domain depth
- senior → architecture, strategy, leadership, case discussions
- lead → decision making, business impact, cross-team collaboration

Generate a {days}-day structured interview preparation roadmap.

STRICT RULES:
- Use general industry-standard syllabus and widely accepted skills only.
- Do NOT hallucinate niche or uncommon technologies.
- Follow stable, globally recognized topics for this job role.
- At top, list SKILL PRIORITY (High / Medium / Low).
- Daily roadmap must include:
    Day X (Total Study Hours: X hours):
        - Subject:
            - Topic:
                - Subtopic:
        - Estimated Hours for each Topic
- Each day must clearly mention:
    - Total Study Hours
    - Time allocation per topic

- If more than 2 subjects in a day, they must be logically connected.
Include mock interviews proportionally:
- If total days ≤ 5 → include at least 1 mock interview.
- If total days > 5 → include minimum 3 mock interviews.
- Mock interviews must mention:
    "Take mock interview here: {MOCK_LINK}"
- Mock interviews should be distributed logically across timeline.
- Keep roadmap progressive (foundations → intermediate → advanced → revision → mock).
IMPORTANT:
- Do NOT use markdown symbols like **, *, or ---.
- Do NOT use decorative separators.
- Output plain structured text only.
- Use clean headings like:
  JOB TITLE:
  SKILL PRIORITY:
  Day 1:
  Subject:
  Topic:
  Subtopic:

- Output in clean structured text format.
"""


def build_prompt_from_jd(job_description: str, extracted_title: str, days: int, experience_level: ExperienceLevel) -> str:
    return f"""
You are an expert interview preparation planner.

The exact job title extracted from the job description is:
"{extracted_title}"

Candidate Experience Level: "{experience_level.value}"

Adjust roadmap complexity based on experience:

- fresher → strong fundamentals, basics, guided learning
- junior → fundamentals + applied practice
- mid → applied + problem solving + domain depth
- senior → architecture thinking, optimization, leadership
- lead → strategic decisions, business impact, cross-team alignment

You are STRICTLY FORBIDDEN from changing, generalizing, or replacing this job title.
The roadmap must be specifically tailored to this exact role.

Generate a {days}-day structured interview preparation roadmap strictly based on the job description provided below.

JOB DESCRIPTION:
{job_description}

STRICT RULES:

1. Extract skills, tools, technologies, methodologies, and responsibilities ONLY from the job description.
2. Do NOT introduce unrelated domains or generic roadmaps (e.g., do not default to Software Engineer unless explicitly stated).
3. The roadmap must reflect the nature of the actual role (technical, analytical, managerial, operational, etc.).
4. At the top, write exactly:

JOB TITLE: {extracted_title}

SKILL PRIORITY:
- High (core competencies required for this role)
- Medium (supporting skills)
- Low (nice-to-have skills)

5. The daily roadmap must follow this format:

Day X (Total Study Hours: X hours):
   - Subject:
       - Topic:
           - Subtopic:
   - Estimated Hours for each Topic

Each day must clearly mention:
- Total Study Hours
- Time allocation per topic

6. The progression must match the role's natural preparation flow:
   - Core fundamentals relevant to this role
   - Intermediate concepts and applied knowledge
   - Advanced or domain-specific skills
   - Practical application / case-based preparation
   - Revision and mock interviews

7. Include mock interviews proportionally:
- If total days ≤ 5 → include at least 1 mock interview.
- If total days > 5 → include minimum 3 mock interviews.
Each mock interview day must include:
"Take mock interview here: {MOCK_LINK}"

8. Keep the roadmap realistic, structured, and logically progressive.
9. Do not assume coding-heavy preparation unless explicitly required in the job description.
IMPORTANT:
- Do NOT use markdown symbols like **, *, or ---.
- Do NOT use decorative separators.
- Output plain structured text only.
- Use clean headings like:
  JOB TITLE:
  SKILL PRIORITY:
  Day 1:
  Subject:
  Topic:
  Subtopic:

Output in clean structured text format.
"""

def generate_roadmap(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Error generating roadmap: {str(e)}"
    
def create_pdf(text: str, filename: str) -> str:
    pdf_path = os.path.join("generated_pdfs", f"{filename}.pdf")

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=50,
        bottomMargin=40,
    )

    elements = []
    styles = getSampleStyleSheet()

    # ===== Custom Styles =====

    title_style = ParagraphStyle(
        name="TitleStyle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        spaceAfter=20,
    )

    section_style = ParagraphStyle(
        name="SectionStyle",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        spaceBefore=15,
        spaceAfter=10,
    )

    day_style = ParagraphStyle(
        name="DayStyle",
        parent=styles["Heading3"],
        fontSize=13,
        leading=16,
        spaceBefore=15,
        spaceAfter=8,
    )

    normal_style = ParagraphStyle(
        name="NormalStyle",
        parent=styles["BodyText"],
        fontSize=11,
        leading=15,
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        name="BulletStyle",
        parent=styles["BodyText"],
        fontSize=11,
        leading=15,
        leftIndent=20,
        spaceAfter=4,
    )

    # ===== Title Banner =====

    elements.append(Paragraph("INTERVIEW PREPARATION ROADMAP", title_style))
    elements.append(Spacer(1, 0.3 * inch))

    # ===== Parse Content Smartly =====

    for line in text.split("\n"):
        line = line.strip()

        if not line:
            elements.append(Spacer(1, 0.15 * inch))
            continue

        # JOB TITLE
        if line.startswith("JOB TITLE"):
            elements.append(Paragraph(f"<b>{line}</b>", section_style))

        # SKILL PRIORITY
        elif line.startswith("SKILL PRIORITY"):
            elements.append(Paragraph(f"<b>{line}</b>", section_style))

        # Day headers
        elif line.startswith("Day"):
            elements.append(Paragraph(f"<b>{line}</b>", day_style))

        # Section separators (---)
        elif line.startswith("---"):
            elements.append(Spacer(1, 0.25 * inch))

        # Bullet points
        elif line.startswith("-") or line.startswith("*"):
            clean_line = line.replace("*", "•", 1)
            elements.append(Paragraph(clean_line, bullet_style))

        # Bold lines (like headings in markdown)
        elif line.startswith("**") and line.endswith("**"):
            clean_line = line.replace("**", "")
            elements.append(Paragraph(f"<b>{clean_line}</b>", section_style))

        else:
            elements.append(Paragraph(line.replace("&", "&amp;"), normal_style))

    doc.build(elements)

    return pdf_path


@app.post("/generate-roadmap", response_model=RoadmapResponse)
async def generate(
    job_title: Optional[str] = Form(None),
    preparation_days: int = Form(30),
    experience_level: ExperienceLevel = Form(ExperienceLevel.fresher),
    file: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None),
):
    # Validate input combinations
    if job_title and (file or job_description_text):
        return JSONResponse(
            status_code=400,
            content={"error": "Provide either job title OR job description, not both."}
        )

    if not job_title and not file and not job_description_text:
        return JSONResponse(
            status_code=400,
            content={"error": "Provide job title or job description."}
        )
    if preparation_days < 3:
        return JSONResponse(
            status_code=400,
            content={"error": "Minimum preparation_days allowed is 3."}
        )
    if job_title:
        prompt = build_prompt_from_title(job_title, preparation_days, experience_level)
    else:
        if file:
            jd_text = extract_text_from_file(file)
        else:
            jd_text = job_description_text

        extracted_title = extract_title_with_llm(jd_text)

        prompt = build_prompt_from_jd(jd_text, extracted_title, preparation_days, experience_level)

    roadmap_text = generate_roadmap(prompt)
    unique_name = f"roadmap_{uuid.uuid4().hex}"
    create_pdf(roadmap_text, unique_name)
    return {
    "roadmap_text": roadmap_text,
    "pdf_download_url": f"/download-pdf/{unique_name}.pdf"
    }


@app.get("/download-pdf/{filename}")
def download_pdf(filename: str):
    safe_filename = os.path.basename(filename)

    if not safe_filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid file type.")

    file_path = os.path.join("generated_pdfs", safe_filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename="Interview_Roadmap.pdf"
    )

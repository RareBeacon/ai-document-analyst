"""
AI Document Analyst
====================
Reads contracts, legal documents, and PDFs using GPT-4o Vision.
Extracts key clauses, flags risky language, summarizes obligations,
and answers natural language questions about the document.

Real-world use: Legal teams, procurement, HR (employment contracts),
real estate, startups reviewing investor agreements.
"""

import os, json, base64
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from openai import OpenAI
import PyPDF2

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ── DOCUMENT TYPES & THEIR KEY CLAUSES ───────────────────────────────────────

DOCUMENT_PROFILES = {
    "employment_contract": {
        "key_clauses": ["salary", "start_date", "notice_period", "non_compete", "ip_ownership",
                        "termination_conditions", "benefits", "probation_period"],
        "red_flags": ["perpetual non-compete", "unlimited overtime", "IP assignment beyond employment",
                      "no severance", "unilateral amendment rights"],
    },
    "saas_agreement": {
        "key_clauses": ["subscription_fee", "payment_terms", "data_ownership", "sla_uptime",
                        "liability_cap", "termination", "auto_renewal", "data_deletion"],
        "red_flags": ["no SLA", "unlimited liability", "data ownership to vendor",
                      "no refund policy", "auto-renewal without notice"],
    },
    "nda": {
        "key_clauses": ["duration", "scope", "excluded_information", "permitted_disclosures",
                        "governing_law", "return_of_information", "remedies"],
        "red_flags": ["perpetual duration", "overly broad scope", "no mutual obligations",
                      "no carve-outs for public information"],
    },
    "investor_agreement": {
        "key_clauses": ["investment_amount", "equity_stake", "valuation", "board_seats",
                        "liquidation_preference", "anti_dilution", "vesting", "drag_along"],
        "red_flags": ["participating preferred", "full ratchet anti-dilution",
                      "excessive board control", "broad drag-along rights"],
    },
    "general": {
        "key_clauses": ["parties", "obligations", "payment_terms", "termination",
                        "liability", "dispute_resolution", "governing_law"],
        "red_flags": ["one-sided termination", "unlimited liability", "no dispute process"],
    },
}


# ── PDF EXTRACTOR ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using PyPDF2."""
    text = ""
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"PDF extraction error: {e}")
    return text


def encode_image_for_vision(image_path: str) -> str:
    """Encode image to base64 for GPT-4o Vision."""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


# ── DOCUMENT TYPE DETECTOR ────────────────────────────────────────────────────

def detect_document_type(text: str) -> str:
    """Automatically identify what kind of document this is."""
    prompt = f"""
What type of legal/business document is this? Choose ONE:
employment_contract, saas_agreement, nda, investor_agreement, general

Respond with ONLY the type, nothing else.

Document excerpt:
{text[:1000]}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=20,
    )
    doc_type = response.choices[0].message.content.strip().lower()
    return doc_type if doc_type in DOCUMENT_PROFILES else "general"


# ── CLAUSE EXTRACTOR ──────────────────────────────────────────────────────────

def extract_key_clauses(text: str, doc_type: str) -> dict:
    """Extract all key clauses and their values from the document."""
    profile  = DOCUMENT_PROFILES.get(doc_type, DOCUMENT_PROFILES["general"])
    clauses  = profile["key_clauses"]

    prompt = f"""
You are a senior contract attorney. Extract these key clauses from the document.
For each clause, provide the exact value/terms found, or "NOT FOUND" if absent.

CLAUSES TO EXTRACT:
{json.dumps(clauses)}

Return JSON where each key is a clause name and value is what the document says.
Include a "verbatim_quote" (under 50 words) and a "plain_english" explanation.

Format:
{{
  "clause_name": {{
    "found": true/false,
    "verbatim_quote": "exact text from document",
    "plain_english": "what this means in simple terms",
    "page_section": "where to find it"
  }}
}}

DOCUMENT:
{text[:8000]}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=2000,
    )
    return json.loads(response.choices[0].message.content)


# ── RISK SCANNER ──────────────────────────────────────────────────────────────

def scan_for_risks(text: str, doc_type: str) -> list[dict]:
    """Identify risky, one-sided, or unusual clauses."""
    profile   = DOCUMENT_PROFILES.get(doc_type, DOCUMENT_PROFILES["general"])
    red_flags = profile["red_flags"]

    prompt = f"""
You are a legal risk analyst protecting the interests of the party SIGNING this document.
Scan for problematic clauses, unfair terms, hidden risks, and missing protections.

Known red flags for this document type:
{json.dumps(red_flags)}

Also look for:
- Unlimited liability exposure
- One-sided termination rights
- Automatic renewal traps
- Jurisdiction clauses that are unfavorable
- Missing dispute resolution process
- Vague or undefined terms that could be interpreted against you
- Missing clauses that SHOULD be there

Return JSON array:
[
  {{
    "risk_type": "financial/legal/operational/reputational",
    "severity": "critical/high/medium/low",
    "clause_location": "where in document",
    "issue": "what is wrong",
    "verbatim": "exact problematic text (under 40 words)",
    "risk_explanation": "why this is dangerous",
    "recommended_action": "what to negotiate or add"
  }}
]

DOCUMENT:
{text[:8000]}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=2000,
    )
    data = json.loads(response.choices[0].message.content)
    return data.get("risks", data) if isinstance(data, dict) else data


# ── EXECUTIVE SUMMARY GENERATOR ───────────────────────────────────────────────

def generate_executive_summary(text: str, doc_type: str, clauses: dict, risks: list) -> str:
    """Generate a plain-English summary a non-lawyer can understand."""
    critical_risks = [r for r in risks if r.get("severity") in ["critical", "high"]]

    prompt = f"""
Write an executive summary of this {doc_type.replace('_',' ')} for a busy executive.
They are NOT a lawyer. Write plainly.

Include:
1. What is this document? (1 sentence)
2. Key obligations for each party (bullet points)
3. Most important terms (money, time, scope)
4. Top 3 risks or concerns
5. Overall recommendation: Sign as-is / Negotiate these points / Do not sign

Key clauses found: {json.dumps({k: v.get('plain_english') for k,v in clauses.items() if v.get('found')}, indent=2)}
Critical risks: {json.dumps([r.get('issue') for r in critical_risks[:5]], indent=2)}

Write under 300 words. Use plain language. Be direct.
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
    )
    return response.choices[0].message.content


# ── Q&A INTERFACE ─────────────────────────────────────────────────────────────

class DocumentQA:
    """
    Ask any question about the document in plain English.
    Maintains conversation context for follow-up questions.
    """
    def __init__(self, document_text: str, analysis: dict):
        self.document   = document_text
        self.analysis   = analysis
        self.history    = []
        self.system     = f"""
You are a legal document expert. Answer questions about this document accurately.
Always cite the specific section or clause you're referencing.
If something is NOT in the document, say so clearly.
Be concise — 2-3 sentences unless the question requires more detail.

DOCUMENT ANALYSIS CONTEXT:
{json.dumps(analysis, indent=2)[:2000]}

FULL DOCUMENT:
{document_text[:6000]}
"""

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        messages = [{"role": "system", "content": self.system}] + self.history[-10:]

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=400,
        )
        answer = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": answer})
        return answer


# ── REPORT BUILDER ────────────────────────────────────────────────────────────

def build_analysis_report(doc_type: str, clauses: dict, risks: list, summary: str) -> str:
    """Format the complete analysis as a structured report."""
    severity_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}

    lines = [
        "═" * 65,
        f"AI DOCUMENT ANALYSIS REPORT",
        f"Document Type: {doc_type.replace('_', ' ').title()}",
        "═" * 65,
        "",
        "EXECUTIVE SUMMARY",
        "─" * 40,
        summary,
        "",
        "KEY CLAUSES FOUND",
        "─" * 40,
    ]

    for name, data in clauses.items():
        if isinstance(data, dict):
            found = data.get("found", False)
            status = "✅" if found else "❌ NOT FOUND"
            lines.append(f"\n{status} {name.replace('_', ' ').upper()}")
            if found:
                lines.append(f"  Plain English: {data.get('plain_english', '')}")
                if data.get('verbatim_quote'):
                    lines.append(f'  Quote: "{data["verbatim_quote"][:80]}..."')

    lines += ["", "RISKS & RED FLAGS", "─" * 40]

    if not risks:
        lines.append("✅ No significant risks identified.")
    else:
        for risk in sorted(risks, key=lambda x: {"critical":0,"high":1,"medium":2,"low":3}.get(x.get("severity","low"),3)):
            emoji = severity_emoji.get(risk.get("severity","low"), "●")
            lines.append(f"\n{emoji} [{risk.get('severity','?').upper()}] {risk.get('issue', '')}")
            lines.append(f"   Why it matters: {risk.get('risk_explanation','')[:100]}")
            lines.append(f"   Action: {risk.get('recommended_action','')[:100]}")

    lines += ["", "─" * 65, "Generated by AI Document Analyst | For informational purposes only.", "Always consult a qualified attorney for legal decisions."]
    return "\n".join(lines)


# ── ORCHESTRATOR ──────────────────────────────────────────────────────────────

def analyze_document(
    file_path: str = None,
    raw_text: str = None,
    doc_type: str = None,
    interactive: bool = False,
) -> dict:
    """
    Full pipeline: extract → detect type → extract clauses → scan risks → summarize.
    Set interactive=True for Q&A session after analysis.
    """
    # Extract text
    if file_path:
        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            text = extract_text_from_pdf(file_path)
        else:
            text = path.read_text()
    elif raw_text:
        text = raw_text
    else:
        raise ValueError("Provide file_path or raw_text")

    print(f"\n📄 Analyzing document ({len(text.split())} words)...")

    # Detect type
    if not doc_type:
        doc_type = detect_document_type(text)
    print(f"   Type detected: {doc_type.replace('_', ' ').title()}")

    # Extract clauses
    print("   Extracting key clauses...")
    clauses = extract_key_clauses(text, doc_type)

    # Scan risks
    print("   Scanning for risks...")
    risks = scan_for_risks(text, doc_type)
    critical = len([r for r in risks if r.get("severity") in ["critical","high"]])

    # Generate summary
    print("   Generating executive summary...")
    summary = generate_executive_summary(text, doc_type, clauses, risks)

    analysis = {
        "doc_type": doc_type,
        "clauses":  clauses,
        "risks":    risks,
        "summary":  summary,
        "stats":    {
            "total_risks":    len(risks),
            "critical_risks": critical,
            "clauses_found":  len([c for c in clauses.values() if isinstance(c, dict) and c.get("found")]),
        }
    }

    # Print report
    report = build_analysis_report(doc_type, clauses, risks, summary)
    print("\n" + report)

    # Interactive Q&A
    if interactive:
        qa = DocumentQA(text, analysis)
        print("\n\n💬 DOCUMENT Q&A (type 'quit' to exit)")
        print("─" * 40)
        while True:
            question = input("\nYour question: ").strip()
            if question.lower() in ["quit", "exit", "q"]:
                break
            if question:
                answer = qa.ask(question)
                print(f"\nAnswer: {answer}")

    return analysis


# ── SAMPLE CONTRACT (for demo) ────────────────────────────────────────────────

SAMPLE_CONTRACT = """
EMPLOYMENT AGREEMENT

This Employment Agreement ("Agreement") is entered into as of January 1, 2025,
between TechCorp Inc. ("Company") and John Smith ("Employee").

1. POSITION AND START DATE
Employee will serve as Senior Software Engineer commencing January 15, 2025.

2. COMPENSATION
Base salary of $120,000 per year, paid bi-weekly. Employee may be required to work
additional hours as needed without additional compensation.

3. INTELLECTUAL PROPERTY
Employee agrees that all work product, inventions, software, and creative works
developed during AND OUTSIDE of working hours, whether or not related to Company's
business, shall be the exclusive property of the Company.

4. NON-COMPETE
For a period of 5 years following termination, Employee shall not engage in any
business competitive with the Company anywhere in the United States.

5. TERMINATION
Company may terminate this Agreement at any time, with or without cause, with 24 hours
notice. Employee must provide 90 days written notice of resignation.

6. CONFIDENTIALITY
Employee shall maintain confidentiality of all Company information indefinitely,
including after termination of employment.

7. GOVERNING LAW
This Agreement shall be governed by the laws of Delaware. Any disputes must be
resolved through binding arbitration, with costs paid by the Employee.

8. AMENDMENT
Company reserves the right to amend this Agreement at any time without Employee consent.
"""


if __name__ == "__main__":
    result = analyze_document(
        raw_text=SAMPLE_CONTRACT,
        doc_type="employment_contract",
        interactive=False,
    )

    print(f"\n✅ Analysis complete.")
    print(f"   Risks found: {result['stats']['total_risks']} ({result['stats']['critical_risks']} critical)")
    print(f"   Clauses extracted: {result['stats']['clauses_found']}")

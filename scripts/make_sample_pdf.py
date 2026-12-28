"""Generate a small, synthetic public-good PDF for testing ChatMuse.

No real organization or personal data is used. Run from the repo root:

    python scripts/make_sample_pdf.py

Then upload examples/sunrise_scholarship_scheme.pdf in the UI and try:
  - Who is eligible for the Sunrise Community Scholarship?
  - What documents are required?
  - Is there an application fee, and what is the deadline?
  - How much is the monthly travel allowance?  (not in PDF -> abstains)
"""

from pathlib import Path

import fitz

OUTPUT = Path(__file__).resolve().parent.parent / "examples" / "sunrise_scholarship_scheme.pdf"

PAGES = [
    [
        "SUNRISE COMMUNITY SCHOLARSHIP SCHEME 2027 (FICTIONAL SAMPLE)",
        "",
        "Purpose: This fictional scheme supports first-generation students from low-income",
        "households pursuing diploma or undergraduate studies at recognized institutions.",
        "All details below are synthetic and created only for testing document Q&A tools.",
        "",
        "1. Eligibility",
        "- Applicants must be first-generation college students in their family.",
        "- Household annual income must be below 300,000 currency units.",
        "- Applicants must be enrolled full-time at a recognized institution.",
        "",
        "2. Documents Required",
        "- Completed application form signed by the applicant.",
        "- Income certificate issued by a competent local authority.",
        "- Proof of enrollment from the educational institution.",
        "- Two recent passport-size photographs.",
    ],
    [
        "3. Financial Support and Fees",
        "The scholarship covers a one-time book grant of 5,000 currency units per academic year.",
        "There is no application fee. Applicants must never pay agents or intermediaries.",
        "",
        "4. Application Deadline and Submission",
        "Applications for the 2027 cycle close on 31 March 2027.",
        "Submit completed applications at the nearest community help center.",
        "Late applications will not be accepted under any circumstances.",
        "",
        "5. Review and Communication",
        "Shortlisted applicants will be notified within 45 days of the closing date.",
        "Decisions of the selection committee are final for this fictional program.",
    ],
]


def main() -> None:
    doc = fitz.open()
    for lines in PAGES:
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(54, 54, page.rect.width - 54, page.rect.height - 54),
            "\n".join(lines),
            fontsize=11,
            fontname="helv",
            lineheight=1.45,
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

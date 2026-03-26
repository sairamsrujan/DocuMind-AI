"""
Generate realistic PDF test files for all 15 DocuMind AI categories.
Creates 3 distinct PDFs per category (45 total), organized in subfolders.

Usage:
    pip install fpdf2
    python generate_test_pdfs.py
"""

import os
from fpdf import FPDF

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_samples")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CATEGORIES = [
    "Email", "Form", "Letter", "Memo", "News", "Note", "Report",
    "Resume", "Scientific", "advertisement", "budget", "invoice",
    "presentation", "questionnaire", "specification",
]

# Create category subfolders
for cat in CATEGORIES:
    os.makedirs(os.path.join(OUTPUT_DIR, cat), exist_ok=True)


def make_pdf(category: str, filename: str, lines: list):
    """Create a simple PDF with the given text lines in the category subfolder."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(w=0, h=10, text=line[2:], ln=True)
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(w=0, h=8, text=line[3:], ln=True)
            pdf.set_font("Helvetica", size=11)
        elif line == "---":
            pdf.cell(w=0, h=4, text="", ln=True)
        elif line == "":
            pdf.cell(w=0, h=4, text="", ln=True)
        else:
            pdf.set_x(10)
            pdf.multi_cell(w=190, h=6, text=line)
    path = os.path.join(OUTPUT_DIR, category, filename)
    pdf.output(path)
    print(f"  Created: {category}/{filename}")


# ═══════════════════════════════════════════════════════════════════════════
# EMAIL (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Email", "email_marketing_review.pdf", [
    "# EMAIL",
    "", "From: sarah.johnson@techcorp.com", "To: marketing-team@techcorp.com",
    "CC: david.lee@techcorp.com", "Date: March 15, 2024",
    "Subject: Q1 Marketing Campaign Performance Review", "",
    "Dear Team,", "",
    "I wanted to share the results from our Q1 marketing campaign. The digital advertising "
    "initiative exceeded expectations with a 34% increase in lead generation compared to Q4 2023.",
    "", "Key highlights:", "- Social media engagement up 45%",
    "- Email open rate: 28.3% (industry avg: 21%)",
    "- Website traffic increased by 52,000 unique visitors",
    "- Cost per acquisition decreased from $42 to $31", "",
    "Please review the attached detailed report.", "",
    "Best regards,", "Sarah Johnson", "VP of Marketing", "Phone: (555) 234-5678",
])

make_pdf("Email", "email_project_update.pdf", [
    "# EMAIL",
    "", "From: mike.chen@devteam.io", "To: engineering@devteam.io",
    "Date: April 2, 2024", "Subject: Sprint 14 Completion Update", "",
    "Hi everyone,", "",
    "Sprint 14 is now complete. Here's a quick status update on deliverables:",
    "", "Completed:", "- User authentication module (OAuth 2.0 integration)",
    "- Database migration scripts for v3.2",
    "- API rate limiting implementation",
    "- Bug fix: session timeout handling", "",
    "Carried over to Sprint 15:", "- Dashboard redesign (70% complete)",
    "- Mobile app push notifications", "",
    "Velocity: 38 story points (target was 40). Good job team!",
    "", "Thanks,", "Mike Chen", "Engineering Lead",
])

make_pdf("Email", "email_meeting_followup.pdf", [
    "# EMAIL",
    "", "From: jessica.park@globalcorp.com", "To: stakeholders@globalcorp.com",
    "CC: ceo@globalcorp.com", "Date: February 28, 2024",
    "Subject: Board Meeting Follow-Up - Action Items", "",
    "Dear Stakeholders,", "",
    "Thank you for attending yesterday's board meeting. Below are the key action items:",
    "", "1. CFO to prepare Q2 financial projections by March 15",
    "2. VP Sales to present new market entry strategy",
    "3. Legal to review partnership agreement with TechVentures",
    "4. HR to finalize the employee wellness program proposal", "",
    "Next meeting scheduled for March 25, 2024 at 2:00 PM EST.",
    "", "Regards,", "Jessica Park", "Executive Assistant to the CEO",
    "Email: jessica.park@globalcorp.com", "Phone: +1-212-555-0147",
])

# ═══════════════════════════════════════════════════════════════════════════
# FORM (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Form", "form_employee_registration.pdf", [
    "# APPLICATION FORM", "", "EMPLOYEE REGISTRATION FORM",
    "Form No: HR-2024-0892", "Date: _____________", "---",
    "SECTION A: PERSONAL INFORMATION", "",
    "Full Name: ______________________________",
    "Date of Birth: ____/____/________",
    "Gender:  [ ] Male  [ ] Female  [ ] Other",
    "Marital Status:  [ ] Single  [ ] Married  [ ] Divorced", "",
    "Address: ________________________________",
    "City: _____________  State: ____  ZIP: _______",
    "Phone: (___) ___-____",
    "Email: __________________________________", "",
    "SECTION B: EMERGENCY CONTACT", "",
    "Name: __________________________________",
    "Relationship: ___________________________",
    "Phone: (___) ___-____", "",
    "Signature: ________________  Date: ________",
])

make_pdf("Form", "form_insurance_claim.pdf", [
    "# INSURANCE CLAIM FORM", "", "CLAIM SUBMISSION FORM",
    "Policy Number: __________________",
    "Claim Reference: CLM-____________", "---",
    "POLICYHOLDER INFORMATION", "",
    "Full Name: ______________________________",
    "Policy Type:  [ ] Health  [ ] Auto  [ ] Property  [ ] Life",
    "Contact Number: _________________________",
    "Email Address: __________________________", "",
    "INCIDENT DETAILS", "",
    "Date of Incident: ____/____/________",
    "Location: ______________________________",
    "Description of Incident:",
    "___________________________________________________________",
    "___________________________________________________________", "",
    "AMOUNT CLAIMED: $______________",
    "Supporting Documents Attached:  [ ] Yes  [ ] No", "",
    "I hereby certify that the information provided is accurate.",
    "Signature: ________________  Date: ________",
])

make_pdf("Form", "form_course_enrollment.pdf", [
    "# ENROLLMENT FORM", "", "COURSE ENROLLMENT APPLICATION",
    "Academic Year: 2024-2025",
    "Application ID: ENR-__________", "---",
    "STUDENT INFORMATION", "",
    "Full Name: ______________________________",
    "Student ID: _____________________________",
    "Date of Birth: ____/____/________",
    "Email: __________________________________",
    "Phone: __________________________________", "",
    "COURSE SELECTION", "",
    "Program:  [ ] Undergraduate  [ ] Graduate  [ ] Certificate",
    "Department: _____________________________",
    "Course 1: ______________________________",
    "Course 2: ______________________________",
    "Course 3: ______________________________", "",
    "PAYMENT", "",
    "Tuition Fee: $______________",
    "Payment Method:  [ ] Credit Card  [ ] Bank Transfer  [ ] Financial Aid", "",
    "Student Signature: ________________  Date: ________",
])

# ═══════════════════════════════════════════════════════════════════════════
# LETTER (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Letter", "letter_property_acquisition.pdf", [
    "# OFFICIAL LETTER", "",
    "Anderson & Associates Law Firm", "1250 Broadway, Suite 400",
    "New York, NY 10001", "", "March 18, 2024", "",
    "Mr. Robert Chen", "456 Elm Street", "Brooklyn, NY 11201", "",
    "Dear Mr. Chen,", "",
    "RE: Property Acquisition Agreement - Lot 47B, Industrial Park", "",
    "We are writing to confirm the successful completion of the due diligence process "
    "for the above-referenced property acquisition. The closing date has been scheduled "
    "for April 5, 2024, at our offices.", "",
    "Please bring:", "1. Government-issued photo identification",
    "2. Proof of insurance coverage",
    "3. Certified bank check for $245,000.00", "",
    "Sincerely,", "", "Jennifer Anderson, Esq.", "Senior Partner",
])

make_pdf("Letter", "letter_job_offer.pdf", [
    "# OFFICIAL LETTER", "",
    "TechStart Inc.", "500 Innovation Drive",
    "San Jose, CA 95134", "", "April 1, 2024", "",
    "Ms. Emily Watson", "789 Oak Avenue", "Palo Alto, CA 94301", "",
    "Dear Ms. Watson,", "",
    "RE: Offer of Employment - Senior Data Scientist", "",
    "We are pleased to extend an offer of employment for the position of Senior Data "
    "Scientist at TechStart Inc. The details of the offer are as follows:", "",
    "- Position: Senior Data Scientist",
    "- Department: AI Research",
    "- Annual Salary: $185,000",
    "- Start Date: May 1, 2024",
    "- Benefits: Full medical, dental, vision, 401(k) match",
    "- Equity: 10,000 stock options (4-year vesting)", "",
    "Please sign and return this letter by April 10, 2024.",
    "", "Warm regards,", "", "David Kim", "Chief Technology Officer",
])

make_pdf("Letter", "letter_complaint_response.pdf", [
    "# OFFICIAL LETTER", "",
    "Customer Relations Department", "MegaCorp Services LLC",
    "3200 Commerce Way", "Dallas, TX 75201", "", "March 25, 2024", "",
    "Mr. James Thompson", "1422 Pine Street", "Austin, TX 78701", "",
    "Dear Mr. Thompson,", "",
    "RE: Complaint Reference #CR-2024-08819", "",
    "Thank you for bringing your concerns to our attention regarding the service "
    "disruption you experienced on March 12, 2024. We sincerely apologize for the "
    "inconvenience this has caused.", "",
    "After a thorough investigation, we have identified the root cause and implemented "
    "corrective measures. As a gesture of goodwill, we have credited $150.00 to your "
    "account (Account #: 4829-7731).", "",
    "Sincerely,", "", "Maria Gonzalez", "Director of Customer Relations",
])

# ═══════════════════════════════════════════════════════════════════════════
# MEMO (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Memo", "memo_wfh_policy.pdf", [
    "# MEMORANDUM", "", "INTERNAL MEMORANDUM", "---",
    "TO:      All Department Heads",
    "FROM:    Linda Martinez, Chief Operating Officer",
    "DATE:    March 20, 2024",
    "RE:      Updated Work-From-Home Policy Effective April 1, 2024", "---", "",
    "This memo is to inform all department heads of the revised work-from-home policy.",
    "", "SUMMARY OF CHANGES:", "",
    "1. Employees may now work remotely up to 3 days per week.",
    "2. Core in-office hours are Tuesday and Thursday, 10:00 AM to 3:00 PM.",
    "3. Monthly in-person team meetings are mandatory for all departments.", "",
    "Please distribute this information to your teams by March 25, 2024.",
    "", "CC: Human Resources, IT Department, Legal",
])

make_pdf("Memo", "memo_security_update.pdf", [
    "# MEMORANDUM", "", "SECURITY ADVISORY MEMO", "---",
    "TO:      All Employees",
    "FROM:    IT Security Team",
    "DATE:    April 5, 2024",
    "RE:      Mandatory Password Reset and MFA Enforcement", "---", "",
    "Effective April 15, 2024, all employees are required to:", "",
    "1. Reset their corporate passwords (minimum 14 characters)",
    "2. Enable multi-factor authentication (MFA) on all accounts",
    "3. Complete the cybersecurity awareness training module",
    "4. Report any suspicious emails to security@company.com", "",
    "Failure to comply by the deadline will result in temporary account suspension.",
    "", "For assistance, contact the IT Help Desk at ext. 4500.",
    "", "CC: HR Department, Legal, Executive Team",
])

make_pdf("Memo", "memo_budget_freeze.pdf", [
    "# MEMORANDUM", "", "CONFIDENTIAL MEMO", "---",
    "TO:      Department Directors",
    "FROM:    CFO, Robert Hayes",
    "DATE:    March 28, 2024",
    "RE:      Q2 Budget Freeze - Immediate Action Required", "---", "",
    "Due to projected revenue shortfalls, a temporary budget freeze is in effect "
    "for all non-essential expenditures starting April 1, 2024.", "",
    "AFFECTED AREAS:",
    "- Travel and conference budgets: Suspended",
    "- New equipment purchases: Requires CFO pre-approval",
    "- Contractor engagements: Frozen (existing contracts honored)",
    "- Training programs: Limited to mandatory compliance only", "",
    "This measure will be reviewed at the end of Q2.",
    "", "CC: CEO, Board of Directors",
])

# ═══════════════════════════════════════════════════════════════════════════
# NEWS (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("News", "news_ai_investment.pdf", [
    "# TECH INDUSTRY NEWS", "",
    "## Global AI Investments Surge to $180 Billion in 2024", "",
    "By James Mitchell, Technology Correspondent",
    "Published: March 19, 2024", "",
    "NEW YORK -- Global investments in artificial intelligence reached $180 billion "
    "in 2024, according to a report by the International Technology Research Institute.",
    "",
    "Generative AI applications accounted for 42% of total spending. The US led with "
    "$72 billion, followed by China ($45B) and the EU ($28B). India emerged as the "
    "fastest-growing market with 156% year-over-year increase.", "",
    "Related stories: AI Regulation Update, p.4 | Market Analysis, p.12",
])

make_pdf("News", "news_climate_summit.pdf", [
    "# WORLD NEWS", "",
    "## UN Climate Summit Reaches Historic Agreement on Carbon Emissions", "",
    "By Sarah Wallace, Environment Editor",
    "Published: April 8, 2024 | Updated 6:30 PM GMT", "",
    "GENEVA -- World leaders at the UN Climate Summit agreed to a landmark deal "
    "requiring all participating nations to reduce carbon emissions by 50% by 2035.",
    "",
    "The agreement, signed by 194 countries, includes a $500 billion climate finance "
    "package for developing nations. Key provisions include phasing out coal power by "
    "2030 in developed countries and establishing a global carbon market.", "",
    "Environmental groups praised the deal as 'a turning point in the fight against "
    "climate change,' while some industrial nations expressed concerns about "
    "implementation timelines.",
])

make_pdf("News", "news_tech_merger.pdf", [
    "# BUSINESS NEWS", "",
    "## MegaTech Announces $45 Billion Acquisition of CloudBase Systems", "",
    "By Robert Chang, Business Reporter",
    "Published: March 30, 2024", "",
    "SAN FRANCISCO -- MegaTech Corporation announced today it has reached a definitive "
    "agreement to acquire CloudBase Systems for $45 billion in a combination of cash "
    "and stock, creating the world's third-largest cloud computing provider.", "",
    "The deal, expected to close in Q3 2024, will combine MegaTech's AI capabilities "
    "with CloudBase's enterprise infrastructure. The combined entity will serve over "
    "50,000 enterprise customers globally.",
    "", "'This acquisition positions us to lead the next era of intelligent cloud "
    "computing,' said MegaTech CEO Amanda Torres.", "",
    "Shares of MegaTech rose 8.2% on the news, while CloudBase jumped 23.4%.",
])

# ═══════════════════════════════════════════════════════════════════════════
# NOTE (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Note", "note_standup_meeting.pdf", [
    "# NOTE", "", "Meeting Notes - Product Development Standup",
    "Date: March 19, 2024", "Attendees: Tom, Priya, Alex, Jessica", "",
    "Action items:", "",
    "- Tom: Fix authentication bug in login module by Thursday",
    "- Priya: Complete database migration script for v2.3",
    "- Alex: Review pull requests #482 and #485",
    "- Jessica: Update API documentation for new endpoints", "",
    "Discussion:", "- Sprint velocity on track (42/45 story points)",
    "- Customer reported timeout errors on dashboard",
    "- Schedule design review for reporting feature", "",
    "Next meeting: Wednesday, March 20 at 10:00 AM",
])

make_pdf("Note", "note_research_ideas.pdf", [
    "# NOTE", "", "Research Ideas - ML Model Improvement",
    "Date: April 3, 2024", "Author: Dr. Patel", "",
    "Potential approaches to improve classification accuracy:", "",
    "1. Data augmentation - synonym replacement, random insertion",
    "2. Ensemble methods - combine RoBERTa with DeBERTa predictions",
    "3. Increase training data to 500 samples per category",
    "4. Try domain-adaptive pretraining on document corpus",
    "5. Experiment with longer max_length (512 vs 256 tokens)", "",
    "Priority: Start with #3 (easiest) then #1 (proven technique)",
    "", "TODO: Set up experiment tracking with MLflow",
])

make_pdf("Note", "note_client_call.pdf", [
    "# NOTE", "", "Client Call Notes - Acme Corp",
    "Date: March 22, 2024", "Participants: Our team (John, Lisa), Client (Mark, Sue)", "",
    "Key points discussed:", "",
    "- Client wants dashboard ready by April 30 deadline",
    "- Budget approved: $75,000 for Phase 2 development",
    "- Need to integrate with their Salesforce CRM",
    "- Monthly progress reports required", "",
    "Client concerns:",
    "- Data security - need SOC 2 compliance documentation",
    "- Mobile responsiveness is a must-have",
    "- Training for 15 end users needed before launch", "",
    "Follow-up: Send proposal by March 29",
])

# ═══════════════════════════════════════════════════════════════════════════
# REPORT (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Report", "report_sales_performance.pdf", [
    "# ANNUAL PERFORMANCE REPORT", "",
    "## Midwest Regional Sales Report - FY2023", "",
    "Prepared by: Analytics Department", "Report Date: January 15, 2024", "---", "",
    "## Executive Summary", "",
    "The Midwest region achieved revenue of $48.7M in FY2023, a 12.3% increase "
    "over FY2022. This exceeded the $46.0M target by 5.9%.", "",
    "## KPIs", "",
    "Revenue: $48.7M (target: $46.0M) - 105.9%",
    "New Accounts: 342 (target: 300) - 114.0%",
    "Customer Retention: 91.2% (target: 88%)", "",
    "## Recommendations", "",
    "1. Increase Ohio sales headcount by 15%",
    "2. Launch customer loyalty program",
    "3. Invest in CRM automation",
])

make_pdf("Report", "report_incident_analysis.pdf", [
    "# INCIDENT REPORT", "",
    "## System Outage Analysis - March 15, 2024", "",
    "Report ID: IR-2024-0342", "Severity: Critical (P1)",
    "Duration: 4 hours 23 minutes (02:17 - 06:40 UTC)", "---", "",
    "## Impact", "",
    "- 12,400 users affected across North America",
    "- Estimated revenue loss: $340,000",
    "- 847 support tickets generated", "",
    "## Root Cause", "",
    "A misconfigured database connection pool caused cascading failures. The primary "
    "database reached its 500-connection limit, causing application timeout errors.", "",
    "## Corrective Actions", "",
    "1. Increased connection pool to 1,000 (immediate)",
    "2. Implemented connection pooling monitoring alerts",
    "3. Added automatic failover to read replicas",
    "4. Scheduled quarterly load testing",
])

make_pdf("Report", "report_market_research.pdf", [
    "# MARKET RESEARCH REPORT", "",
    "## SaaS Industry Landscape Analysis 2024", "",
    "Prepared by: Strategic Planning Division", "Date: February 2024", "---", "",
    "## Market Size", "",
    "The global SaaS market reached $232B in 2023, projected to grow at 13.7% CAGR "
    "to reach $440B by 2027.", "",
    "## Key Trends", "",
    "1. AI-native SaaS products growing 3x faster than traditional SaaS",
    "2. Vertical SaaS outperforming horizontal in customer retention",
    "3. Usage-based pricing adopted by 45% of new SaaS companies",
    "4. Security and compliance driving enterprise purchasing decisions", "",
    "## Competitor Analysis", "",
    "Top 5 competitors by market share: Salesforce (19%), Microsoft (16%), "
    "SAP (11%), Oracle (9%), ServiceNow (7%)", "",
    "## Recommendation", "",
    "Focus on AI-native vertical solutions with usage-based pricing.",
])

# ═══════════════════════════════════════════════════════════════════════════
# RESUME (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Resume", "resume_software_engineer.pdf", [
    "# RESUME", "", "PRIYA SHARMA", "Senior Software Engineer", "",
    "Email: priya.sharma@email.com | Phone: (555) 987-6543",
    "LinkedIn: linkedin.com/in/priyasharma", "Location: San Francisco, CA", "---", "",
    "## PROFESSIONAL SUMMARY", "",
    "Results-driven software engineer with 7+ years building scalable distributed "
    "systems. Expertise in Python, Java, cloud architecture (AWS/GCP), and ML pipelines.", "",
    "## EXPERIENCE", "",
    "Senior Software Engineer, Google LLC (2021 - Present)",
    "- Architected data pipeline handling 2M+ events/second",
    "- Led migration of 40+ microservices to GCP",
    "- Reduced infrastructure costs by $1.2M annually", "",
    "## SKILLS", "",
    "Languages: Python, Java, Go, TypeScript, SQL",
    "Cloud: AWS, GCP, Kubernetes, Docker, Terraform",
])

make_pdf("Resume", "resume_data_analyst.pdf", [
    "# RESUME", "", "JAMES WILSON", "Data Analyst", "",
    "Email: james.wilson@email.com | Phone: (555) 321-9876",
    "Location: Chicago, IL", "---", "",
    "## SUMMARY", "",
    "Analytical professional with 4 years of experience in data analysis, visualization, "
    "and business intelligence. Proficient in SQL, Python, Tableau, and Power BI.", "",
    "## EXPERIENCE", "",
    "Data Analyst, DataDriven Inc. (2022 - Present)",
    "- Built automated reporting dashboards serving 200+ stakeholders",
    "- Identified $2.5M in cost savings through supply chain optimization",
    "- Developed predictive models for customer churn (AUC: 0.89)", "",
    "Junior Data Analyst, AnalyticsCo (2020 - 2022)",
    "- Performed A/B testing for marketing campaigns",
    "- Created ETL pipelines processing 10M+ daily records", "",
    "## EDUCATION", "",
    "M.S. Statistics, University of Chicago (2020)",
    "B.S. Mathematics, Purdue University (2018)", "",
    "## SKILLS", "",
    "Python, R, SQL, Tableau, Power BI, Excel, Spark",
])

make_pdf("Resume", "resume_product_manager.pdf", [
    "# RESUME", "", "ALEX MARTINEZ", "Product Manager", "",
    "Email: alex.martinez@email.com | Phone: (555) 456-7890",
    "Location: Seattle, WA", "---", "",
    "## SUMMARY", "",
    "Product manager with 6 years of experience launching B2B SaaS products. "
    "Track record of driving 40%+ revenue growth through data-informed product strategy.", "",
    "## EXPERIENCE", "",
    "Senior Product Manager, CloudTech Solutions (2021 - Present)",
    "- Launched enterprise analytics platform generating $12M ARR in first year",
    "- Grew user base from 5K to 45K through product-led growth strategy",
    "- Managed cross-functional team of 18 engineers and designers", "",
    "Product Manager, StartupXYZ (2018 - 2021)",
    "- Led mobile app development from concept to 500K downloads",
    "- Implemented OKR framework across 4 product teams", "",
    "## EDUCATION", "",
    "MBA, Stanford GSB (2018)", "B.S. Computer Science, UC Berkeley (2014)", "",
    "## SKILLS", "",
    "Product Strategy, Agile/Scrum, SQL, A/B Testing, Figma, JIRA",
])

# ═══════════════════════════════════════════════════════════════════════════
# SCIENTIFIC (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("Scientific", "scientific_medical_imaging.pdf", [
    "# SCIENTIFIC PAPER", "",
    "## Deep Learning for Medical Image Segmentation: A Survey", "",
    "Authors: Dr. Wei Zhang(1), Dr. Emily Roberts(2)",
    "(1) MIT CSAIL, (2) Oxford University", "",
    "## Abstract", "",
    "This paper surveys deep learning methods for medical image segmentation, "
    "covering 247 publications from 2019-2024. We evaluate U-Net, Transformer-based, "
    "and hybrid architectures across five benchmark datasets.", "",
    "## Results", "",
    "Mean Dice scores: U-Net (0.847), Attention U-Net (0.871), TransUNet (0.889), "
    "nnU-Net (0.903), Swin-UNet (0.912).", "",
    "## References", "",
    "[1] Ronneberger O et al. U-Net. MICCAI 2015.",
    "[2] Dosovitskiy A et al. ViT. ICLR 2021.",
])

make_pdf("Scientific", "scientific_nlp_benchmark.pdf", [
    "# SCIENTIFIC PAPER", "",
    "## Benchmarking Large Language Models on Domain-Specific Tasks", "",
    "Authors: A. Kumar(1), B. Li(2), C. Johnson(1)",
    "(1) Stanford NLP Group, (2) Google DeepMind", "",
    "## Abstract", "",
    "We present a comprehensive benchmark evaluating 12 large language models across "
    "8 domain-specific tasks including legal reasoning, medical Q&A, financial analysis, "
    "and scientific literature review. Models ranged from 7B to 70B parameters.", "",
    "## Key Findings", "",
    "1. Domain-specific fine-tuning improved accuracy by 15-23% across all tasks",
    "2. Retrieval-augmented generation reduced hallucination by 67%",
    "3. Smaller models (7B) with fine-tuning outperformed larger models (70B) "
    "without fine-tuning on 5 of 8 tasks", "",
    "## Conclusion", "",
    "Domain adaptation remains critical for reliable LLM deployment in specialized fields.",
])

make_pdf("Scientific", "scientific_climate_model.pdf", [
    "# SCIENTIFIC PAPER", "",
    "## Machine Learning Approaches for Regional Climate Prediction", "",
    "Authors: Dr. Maria Santos(1), Dr. Hiroshi Tanaka(2)",
    "(1) ETH Zurich, (2) University of Tokyo", "",
    "## Abstract", "",
    "We propose a hybrid physics-ML framework for regional climate prediction that "
    "combines general circulation model outputs with deep neural networks. Our approach "
    "achieves a 34% reduction in RMSE for temperature predictions and 28% for "
    "precipitation forecasts over a 10-year validation period.", "",
    "## Methodology", "",
    "Training data: ERA5 reanalysis dataset (1979-2020), 0.25-degree resolution.",
    "Architecture: Temporal convolutional network with attention mechanism.",
    "Validation: 5-fold temporal cross-validation.", "",
    "## References", "",
    "[1] Rasp S. et al. Deep learning for weather prediction. Nature 2023.",
])

# ═══════════════════════════════════════════════════════════════════════════
# ADVERTISEMENT (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("advertisement", "ad_furniture_sale.pdf", [
    "# ADVERTISEMENT", "", "GRAND OPENING SALE!", "",
    "CALIFORNIA HOME FURNISHINGS", "Your Dream Home Starts Here!", "",
    "THIS WEEKEND ONLY - MARCH 22-24, 2024", "---", "",
    "SAVE UP TO 70% ON EVERYTHING!", "",
    "Living Room Sets .......... Starting at $599 (was $1,999)",
    "King Size Mattresses ...... Starting at $399 (was $1,299)",
    "Dining Room Tables ........ Starting at $299 (was $899)", "",
    "FREE DELIVERY on orders over $500!",
    "0% FINANCING for 24 months!", "",
    "Visit: 2847 Pacific Coast Highway, Santa Monica, CA 90405",
    "Call: 1-800-FURNISH | www.calhomefurnishings.com",
])

make_pdf("advertisement", "ad_tech_product.pdf", [
    "# ADVERTISEMENT", "", "INTRODUCING THE NEXT GENERATION", "",
    "ULTRABOOK PRO X1", "The World's Thinnest Laptop", "",
    "AVAILABLE NOW - Starting at $1,299", "---", "",
    "FEATURES:",
    "- 14-inch 4K OLED Display",
    "- Intel Core Ultra 9 Processor",
    "- 32GB RAM / 1TB SSD",
    "- All-day battery life (18 hours)",
    "- Weighs just 2.1 lbs", "",
    "LIMITED TIME: Free wireless mouse + laptop bag with purchase!", "",
    "Order now at www.ultrabookpro.com",
    "Available at Best Buy, Amazon, and authorized retailers.",
])

make_pdf("advertisement", "ad_restaurant.pdf", [
    "# ADVERTISEMENT", "", "NOW OPEN!", "",
    "SAKURA JAPANESE RESTAURANT", "Authentic Japanese Cuisine", "",
    "GRAND OPENING SPECIAL - 20% OFF ALL ENTREES", "---", "",
    "MENU HIGHLIGHTS:",
    "- Premium Omakase Sushi ........... $85",
    "- Wagyu Beef Teppanyaki .......... $65",
    "- Traditional Ramen Selection .... from $16",
    "- Sake Tasting Flight ............ $35", "",
    "HAPPY HOUR: Mon-Fri 4-6 PM | Half-price appetizers & drinks", "",
    "Reservations: (310) 555-SUSHI",
    "Location: 450 Wilshire Blvd, Beverly Hills, CA 90212",
    "Hours: Tue-Sun 11:30 AM - 10:00 PM | Closed Mondays",
])

# ═══════════════════════════════════════════════════════════════════════════
# BUDGET (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("budget", "budget_it_department.pdf", [
    "# BUDGET DOCUMENT", "",
    "## FY2024-2025 IT DEPARTMENT BUDGET", "",
    "Prepared by: Michael Torres, CIO",
    "Fiscal Period: July 1, 2024 - June 30, 2025", "---", "",
    "Total Proposed Budget: $4,250,000",
    "Previous Year: $3,800,000 (+11.8%)", "",
    "PERSONNEL: $2,763,000",
    "  Salaries & Wages ............... $2,100,000",
    "  Benefits (28%) ................. $588,000",
    "  Training ....................... $75,000", "",
    "TECHNOLOGY: $1,235,000",
    "  Cloud Services ................. $480,000",
    "  Software Licenses .............. $320,000",
    "  Hardware ....................... $250,000",
    "  Cybersecurity .................. $185,000", "",
    "GRAND TOTAL: $4,250,000",
])

make_pdf("budget", "budget_marketing.pdf", [
    "# BUDGET DOCUMENT", "",
    "## Q2 2024 MARKETING BUDGET", "",
    "Prepared by: Lisa Park, VP Marketing",
    "Period: April - June 2024", "---", "",
    "Total Q2 Budget: $850,000", "",
    "DIGITAL ADVERTISING: $340,000",
    "  Google Ads ..................... $150,000",
    "  Social Media Ads .............. $120,000",
    "  Display/Programmatic .......... $70,000", "",
    "CONTENT & CREATIVE: $210,000",
    "  Agency Retainer ............... $120,000",
    "  Freelance Writers ............. $45,000",
    "  Video Production .............. $45,000", "",
    "EVENTS & SPONSORSHIPS: $200,000",
    "  Trade Show (TechConf 2024) .... $120,000",
    "  Webinar Series ................ $30,000",
    "  Community Sponsorships ........ $50,000", "",
    "TOOLS & ANALYTICS: $100,000", "",
    "TOTAL: $850,000",
])

make_pdf("budget", "budget_project_proposal.pdf", [
    "# BUDGET DOCUMENT", "",
    "## PROJECT BUDGET - Website Redesign", "",
    "Project Manager: Kevin O'Brien",
    "Client: Greenfield Marketing", "Timeline: 3 months", "---", "",
    "DEVELOPMENT COSTS",
    "  Senior Developer (480 hrs x $150) ..... $72,000",
    "  Junior Developer (640 hrs x $85) ...... $54,400",
    "  UX Designer (320 hrs x $120) .......... $38,400",
    "  QA Engineer (200 hrs x $95) ........... $19,000", "",
    "THIRD-PARTY COSTS",
    "  Hosting (12 months prepaid) ........... $3,600",
    "  SSL Certificate ...................... $199",
    "  Stock Photography .................... $1,500",
    "  CMS License .......................... $2,400", "",
    "CONTINGENCY (10%) ...................... $19,150", "",
    "GRAND TOTAL: $210,649",
])

# ═══════════════════════════════════════════════════════════════════════════
# INVOICE (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("invoice", "invoice_web_services.pdf", [
    "# INVOICE", "", "INVOICE", "---",
    "Invoice Number: INV-2024-03847",
    "Invoice Date: March 18, 2024",
    "Due Date: April 17, 2024",
    "Payment Terms: Net 30", "",
    "FROM: Pacific Web Solutions, LLC",
    "Email: billing@pacificweb.com", "",
    "BILL TO: Greenfield Marketing Agency", "---", "",
    "Website Redesign (5 pages)      1   $8,500.00   $8,500.00",
    "Custom CMS Integration          1   $3,200.00   $3,200.00",
    "SEO Optimization Package        1   $1,500.00   $1,500.00", "",
    "                               Subtotal:      $13,200.00",
    "                               Tax (9.25%):   $1,221.00",
    "                               TOTAL DUE:     $14,421.00", "",
    "Payment: Wire Transfer, Check, ACH",
])

make_pdf("invoice", "invoice_consulting.pdf", [
    "# INVOICE", "", "PROFESSIONAL SERVICES INVOICE", "---",
    "Invoice Number: INV-2024-05291",
    "Invoice Date: April 5, 2024",
    "Due Date: April 20, 2024",
    "Payment Terms: Net 15", "",
    "FROM: Strategic Consulting Group",
    "123 Business Avenue, Suite 800",
    "Chicago, IL 60601", "",
    "BILL TO: TechStart Inc.", "500 Innovation Drive, San Jose, CA 95134", "---", "",
    "Strategy Workshop (2 days)       1   $12,000.00  $12,000.00",
    "Market Analysis Report           1   $8,500.00   $8,500.00",
    "Follow-up Advisory (8 hrs)       8   $350.00     $2,800.00", "",
    "                               Subtotal:      $23,300.00",
    "                               TOTAL DUE:     $23,300.00", "",
    "Please remit payment within 15 days.",
])

make_pdf("invoice", "invoice_equipment.pdf", [
    "# INVOICE", "", "INVOICE", "---",
    "Invoice No: INV-EQ-78432",
    "Date: March 25, 2024",
    "Due Date: April 24, 2024", "",
    "VENDOR: Industrial Supply Co.",
    "4500 Commerce Blvd, Houston, TX 77001",
    "Phone: (713) 555-0234", "",
    "SHIP TO: MegaCorp Manufacturing", "---", "",
    "Pneumatic Drill Set (HD-500)    2   $1,250.00   $2,500.00",
    "Safety Goggles (Box of 50)      3   $89.00      $267.00",
    "Steel Pipe (10ft, Grade A)     20   $45.00      $900.00",
    "Welding Rods (5kg box)          5   $62.00      $310.00", "",
    "                               Subtotal:      $3,977.00",
    "                               Shipping:      $185.00",
    "                               Tax (8.25%):   $328.10",
    "                               TOTAL:         $4,490.10",
])

# ═══════════════════════════════════════════════════════════════════════════
# PRESENTATION (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("presentation", "presentation_strategy.pdf", [
    "# PRESENTATION", "",
    "## Q2 2024 Strategic Planning", "## Company All-Hands Meeting", "",
    "Presented by: CEO Amanda Williams", "Date: March 20, 2024", "---", "",
    "## Slide 1: Agenda",
    "1. Q1 Performance Recap", "2. Market Landscape",
    "3. Q2 Strategic Priorities", "4. Product Roadmap", "",
    "## Slide 2: Q1 Revenue",
    "Total Revenue: $24.3M (+18% YoY)",
    "Recurring Revenue: $19.1M (79%)",
    "New Customers: 127 enterprises", "",
    "## Slide 3: Q2 Priorities",
    "1. Launch Enterprise Platform v3.0",
    "2. Expand into European markets",
    "3. Scale engineering team from 85 to 120",
])

make_pdf("presentation", "presentation_product_launch.pdf", [
    "# PRESENTATION", "",
    "## DataVault 2.0 - Product Launch", "",
    "Presented by: VP Product, Rachel Kim",
    "Date: April 10, 2024", "---", "",
    "## What's New in DataVault 2.0", "",
    "- AI-powered data quality monitoring",
    "- Real-time collaboration features",
    "- 3x faster query performance",
    "- SOC 2 Type II certified", "",
    "## Target Market",
    "- Mid-market companies (100-5000 employees)",
    "- Primary verticals: Finance, Healthcare, Retail",
    "- Pricing: $15/user/month (Enterprise: custom)", "",
    "## Go-to-Market Plan",
    "Phase 1 (April): Beta launch with 50 selected customers",
    "Phase 2 (May): Public launch + PR campaign",
    "Phase 3 (June): Partner channel activation",
])

make_pdf("presentation", "presentation_investor.pdf", [
    "# PRESENTATION", "",
    "## Series B Fundraising Deck", "## NovaTech AI", "",
    "Founders: Dr. Alex Chen, Maria Santos",
    "Date: March 2024", "---", "",
    "## The Opportunity",
    "- $50B market for enterprise AI automation",
    "- Only 15% of enterprises have adopted AI at scale", "",
    "## Traction",
    "- $8M ARR (growing 120% YoY)",
    "- 85 enterprise customers",
    "- 140% net revenue retention",
    "- Team of 62 (30 engineers)", "",
    "## The Ask",
    "Raising $35M Series B",
    "Use of funds: 60% R&D, 25% Sales, 15% Operations", "",
    "## Financial Projections",
    "2024: $18M ARR",
    "2025: $40M ARR",
    "2026: $85M ARR",
])

# ═══════════════════════════════════════════════════════════════════════════
# QUESTIONNAIRE (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("questionnaire", "questionnaire_customer_satisfaction.pdf", [
    "# QUESTIONNAIRE", "", "CUSTOMER SATISFACTION SURVEY",
    "Survey ID: CS-2024-0342", "---", "",
    "Thank you for using our services. Please complete this survey.", "",
    "Q1. How satisfied are you with our product overall?",
    "  [ ] Very Satisfied  [ ] Satisfied  [ ] Neutral  [ ] Dissatisfied", "",
    "Q2. How likely are you to recommend us? (1-10)",
    "  Score: ____", "",
    "Q3. Which features do you use most?",
    "  [ ] Dashboard  [ ] Reporting  [ ] Analytics  [ ] API", "",
    "Q4. Additional comments:",
    "  ___________________________________________________________", "",
    "Thank you for your participation!",
])

make_pdf("questionnaire", "questionnaire_employee_engagement.pdf", [
    "# QUESTIONNAIRE", "", "ANNUAL EMPLOYEE ENGAGEMENT SURVEY",
    "Survey ID: EES-2024", "Department: ______________", "---", "",
    "Please rate each statement (1=Strongly Disagree, 5=Strongly Agree)", "",
    "Q1. I feel valued at this organization.        [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ]",
    "Q2. I have the resources to do my job well.    [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ]",
    "Q3. My manager supports my development.        [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ]",
    "Q4. Work-life balance is respected here.       [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ]",
    "Q5. I would recommend this company as a        [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ]",
    "    great place to work.", "",
    "Q6. What would most improve your experience?",
    "  ___________________________________________________________", "",
    "All responses are anonymous and confidential.",
])

make_pdf("questionnaire", "questionnaire_health_assessment.pdf", [
    "# QUESTIONNAIRE", "", "PATIENT HEALTH ASSESSMENT FORM",
    "Form ID: PHA-2024-____", "Date: ____/____/________", "---", "",
    "PATIENT INFORMATION",
    "Name: ______________________________",
    "DOB: ____/____/________", "Sex:  [ ] M  [ ] F", "",
    "MEDICAL HISTORY", "",
    "Q1. Do you have any allergies?  [ ] Yes  [ ] No",
    "    If yes, please list: _________________________", "",
    "Q2. Current medications:",
    "    _____________________________________________", "",
    "Q3. Do you have any of the following conditions?",
    "  [ ] Diabetes  [ ] Hypertension  [ ] Heart Disease",
    "  [ ] Asthma    [ ] Cancer          [ ] None", "",
    "Q4. Rate your general health:",
    "  [ ] Excellent  [ ] Good  [ ] Fair  [ ] Poor", "",
    "Patient Signature: ________________  Date: ________",
])

# ═══════════════════════════════════════════════════════════════════════════
# SPECIFICATION (3 variants)
# ═══════════════════════════════════════════════════════════════════════════

make_pdf("specification", "spec_data_platform.pdf", [
    "# TECHNICAL SPECIFICATION", "",
    "## SRS - Enterprise Data Management Platform v4.0", "",
    "Document ID: SRS-EDM-2024-001", "Version: 2.1",
    "Date: March 15, 2024", "Status: Approved", "---", "",
    "## Functional Requirements", "",
    "FR-001: Support CSV, JSON, XML, and Parquet ingestion.",
    "FR-002: Process minimum 100,000 records per second.",
    "FR-003: Configurable data transformations via drag-and-drop UI.",
    "FR-004: Role-based access control (RBAC) with LDAP/SAML.", "",
    "## Non-Functional Requirements", "",
    "NFR-001: 99.95% availability (monthly).",
    "NFR-002: API response under 200ms at 95th percentile.",
    "NFR-003: AES-256 encryption at rest.",
])

make_pdf("specification", "spec_mobile_app.pdf", [
    "# TECHNICAL SPECIFICATION", "",
    "## Mobile Application Requirements - HealthTrack v2.0", "",
    "Document ID: MRS-HT-2024",
    "Author: Mobile Engineering Team",
    "Date: April 2024", "---", "",
    "## Platform Support",
    "- iOS 16+ (iPhone, iPad)",
    "- Android 12+ (phones, tablets)", "",
    "## Functional Requirements", "",
    "FR-001: Biometric authentication (Face ID, fingerprint)",
    "FR-002: Real-time health metrics dashboard",
    "FR-003: Offline data sync with conflict resolution",
    "FR-004: Push notifications for health alerts",
    "FR-005: Integration with Apple Health and Google Fit", "",
    "## Performance Requirements", "",
    "PR-001: App cold start under 2 seconds",
    "PR-002: Maximum memory usage: 150MB",
    "PR-003: Battery impact under 5% per 8-hour session",
])

make_pdf("specification", "spec_api_design.pdf", [
    "# TECHNICAL SPECIFICATION", "",
    "## REST API Design Specification", "",
    "Document: API-SPEC-2024-v3",
    "Author: Backend Architecture Team",
    "Date: March 2024", "---", "",
    "## Overview", "",
    "This document specifies the RESTful API design for the Customer Management "
    "Platform. All endpoints follow OpenAPI 3.0 specification.", "",
    "## Authentication",
    "- OAuth 2.0 with JWT tokens",
    "- Token expiry: 1 hour (refresh: 30 days)",
    "- Rate limit: 1000 requests/minute per API key", "",
    "## Endpoints", "",
    "GET  /api/v2/customers       List customers (paginated)",
    "POST /api/v2/customers       Create new customer",
    "GET  /api/v2/customers/{id}  Retrieve customer",
    "PUT  /api/v2/customers/{id}  Update customer",
    "DELETE /api/v2/customers/{id}  Delete customer", "",
    "## Error Handling",
    "All errors return JSON: {error: string, code: int, details: object}",
    "HTTP codes: 400 (bad request), 401 (unauthorized), 404 (not found), "
    "429 (rate limited), 500 (server error)",
])

# ═══════════════════════════════════════════════════════════════════════════
# DONE
# ═══════════════════════════════════════════════════════════════════════════

# Clean up old flat test files
old_flat_files = [
    "test_email.pdf", "test_form.pdf", "test_letter.pdf", "test_memo.pdf",
    "test_news.pdf", "test_note.pdf", "test_report.pdf", "test_resume.pdf",
    "test_scientific.pdf", "test_advertisement.pdf", "test_budget.pdf",
    "test_invoice.pdf", "test_presentation.pdf", "test_questionnaire.pdf",
    "test_specification.pdf",
]
removed = 0
for f in old_flat_files:
    path = os.path.join(OUTPUT_DIR, f)
    if os.path.exists(path):
        os.remove(path)
        removed += 1

print(f"\n✅ Created 45 test PDFs (3 per category) in: {OUTPUT_DIR}")
print(f"🗑️  Removed {removed} old flat test files.")
print("These files are ready for testing with the DocuMind AI classification pipeline.")

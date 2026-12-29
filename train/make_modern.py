"""
Write modern practice documents, to train the text models on.

    ollama serve                              # if Ollama isn't running yet
    python train/make_modern.py --each 40     # 40 documents for each type

The training images are old scans from the tobacco industry. They have no slides from
today, no data sheets and no typed class notes. So a language model on this computer
(qwen2.5:7b, Apache 2.0) writes such documents, with invented people and companies.

They are saved in DATASETS/.modern/practice.jsonl, one per line. Stop it with Ctrl+C
whenever you like: the next run goes on where it stopped. The kinds in the last places
of each list are never trained on ("part": "val"). They show whether the model also
understands kinds of documents it has not seen.
"""

import argparse
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "DATASETS" / ".modern" / "practice.jsonl"
MODEL = "qwen2.5:7b"
HELD_OUT = 3  # so many kinds of each type are kept for checking

# What people really have of each type. {topic} is filled in at random.
KINDS = {
    "Email": [
        "a short email between two colleagues who work at {topic}, asking for a file and a quick answer",
        "an email reply about {topic}, with the two earlier messages quoted below it, each line starting with >",
        "an automatic email from a shop or service connected to {topic}, about a refund or a changed booking",
        "an email from a student or trainee at {topic} asking for more time",
        "an email from the manager of {topic} to the whole team, with a list of what changes next week",
        "an unhappy customer's email to {topic} about something that went wrong",
        "an email that forwards another message about {topic}, with one line of comment on top",
        "an email with times and a video call link for a meeting about {topic}",
        "an automatic email that confirms a new account or a new password for the website of {topic}",
        "an email with a list of open questions about {topic}, and answers written in between",
    ],
    "Form": [
        "an empty registration form for {topic}, with fields, lines to write on and boxes to tick",
        "a filled in application form for {topic}, with every field followed by its value",
        "a form to ask for leave or time off at {topic}, with places for signatures",
        "a claim form to get money back from {topic}, with sections A, B and C and a declaration",
        "a consent and emergency contact form of {topic}",
        "a form to change an address or bank details at {topic}, for office use only at the bottom",
        "a filled in admission form for {topic}, with date of birth, parents and documents attached",
        "a delivery or handover form of {topic}, with check boxes for the condition of each thing",
        "a government form connected to {topic}, with numbered boxes and instructions in small print",
        "a membership renewal form of {topic}, with payment method boxes",
    ],
    "Letter": [
        "a formal letter from {topic} to a person, with both addresses, date, salutation and signature",
        "a letter of complaint from a resident to {topic}",
        "a cover letter from someone who applies for a job at {topic}",
        "a letter of recommendation for a person who worked at {topic}",
        "a letter that ends a contract with {topic}",
        "a warm personal letter to a relative that also tells about {topic}",
        "a letter from a bank or office that reminds someone about a payment to {topic}",
        "a letter that invites a guest of honour to an event at {topic}",
        "a letter from the head of {topic} to parents or members",
        "a letter that confirms that a person works or studies at {topic}, to whom it may concern",
    ],
    "Memo": [
        "a memorandum inside {topic}, with TO, FROM, DATE and SUBJECT on top, about new working hours",
        "an internal circular of {topic}, with a reference number, addressed to all staff",
        "a short office memo of {topic} about missing keys, noise or cleaning",
        "an interoffice memo of {topic} that explains a new rule in numbered points",
        "a memo from the finance office of {topic} about how to hand in expenses",
        "a memo at {topic} that sums up a decision and says who does what until when",
        "a confidential memo between two managers of {topic} about a problem with a supplier",
        "a memo at {topic} about a holiday, a drill or a visit by inspectors",
        "a notice for the staff board of {topic}, signed by the administrator, with copies to the heads",
        "a memo at {topic} that asks every department for figures by a fixed date",
    ],
    "News": [
        "a newspaper report about {topic}, with a headline, the reporter's name, the city and quotes",
        "an article from a news website about {topic}, with time of update, share buttons and related stories",
        "a local newspaper story about an accident or a theft at {topic}",
        "a business news story about {topic}, with percentages and a quote by an analyst",
        "a press release for journalists about {topic}, with a contact for the media at the end",
        "a sports or culture page story connected to {topic}",
        "a newspaper interview with a person from {topic}, with questions and answers",
        "an opinion column in a newspaper about {topic}",
        "a page with four short news items, one of them about {topic}",
        "a news agency story about {topic} that begins with the city and the date in capital letters",
    ],
    "Note": [
        "typed class notes about the subject behind {topic}: short lines, arrows ->, abbreviations, no full sentences",
        "a shopping or packing list somebody wrote for {topic}, with amounts and crossed out things",
        "quick notes somebody took in a meeting about {topic}: names, decisions, open points, very short",
        "a to-do list for {topic}, with [ ] and [x] and small reminders in brackets",
        "notes for an exam about {topic}: definitions, formulas, 'IMP', 'remember', question marks",
        "a phone message note about {topic}: who called, when, what they want, call back number",
        "a personal diary page or idea list about {topic}, in unfinished sentences",
        "somebody's notes on a book or a video about {topic}, with page numbers or minutes",
        "handwritten steps or a recipe that somebody noted down for {topic}",
        "messy brainstorming notes about {topic}: single words, arrows, numbers, underlined points",
    ],
    "Report": [
        "a monthly progress report about {topic}, with a summary, results, problems and next steps",
        "the introduction and objectives chapter of a student's project report about {topic}",
        "an inspection report of {topic}, with findings, photos mentioned and recommendations",
        "an accident or incident report at {topic}, with time, place, what happened and causes",
        "a yearly report of {topic}, with key figures and a message from the chairperson",
        "a report on a visit or a training at {topic}, day by day",
        "a chapter on system design and implementation in a project report about software for {topic}",
        "an audit report about {topic}, with observations, risk level and answers by the management",
        "a report about a survey done at {topic}: method, results in percent, conclusion",
        "a feasibility report about {topic}, with options, costs, risks and a recommendation",
    ],
    "Resume": [
        "a one page resume of a person with ten years of work at places like {topic}",
        "the CV of a fresh graduate who wants to work at {topic}, with projects, marks and skills",
        "a resume that begins with a profile and key skills, for a manager of {topic}",
        "a resume of a technician or craftsperson with experience at {topic}, with licences and tools",
        "an academic CV of a teacher or researcher who knows {topic}, with publications and courses",
        "a resume written in two columns: contact, languages and hobbies first, then work at {topic}",
        "a biodata for a job at {topic}, with father's name, date of birth and a declaration at the end",
        "the resume of a freelancer whose clients include {topic}, with links to a portfolio",
        "the resume of a student who looks for a summer job at {topic}",
        "the CV of a driver, nurse or cook who has worked at {topic}, with references",
    ],
    "Scientific": [
        "the first page of a journal paper about {topic}: title, authors with universities, abstract, keywords, introduction",
        "a conference paper on machine learning for {topic}: abstract, related work with [1] [2], method",
        "the methods and results section of a study about {topic}, with sample sizes, p values and tables",
        "a preprint about {topic} with equations, a dataset section and a comparison with earlier work",
        "a medical or biology paper connected to {topic}: background, methods, results, conclusions",
        "a review article about the science behind {topic}, with many references in brackets",
        "the discussion, limitations and reference list of a paper about {topic}",
        "a physics, chemistry or engineering paper about {topic}, with a figure caption and units",
        "a social science paper about {topic}, with hypotheses, a regression table and citations (Name, year)",
        "a short poster abstract for a scientific congress about {topic}",
    ],
    "advertisement": [
        "the text of a flyer for {topic}, with a big offer, opening times, address and phone number",
        "a poster for an event at {topic}, with date, place, tickets and sponsors",
        "a brochure page that praises {topic}, with short slogans and a list of advantages",
        "a sale banner for {topic}: percent off, old and new prices, hurry, terms apply",
        "a magazine advertisement for a product connected to {topic}, with a slogan and few words",
        "a small classified advertisement: to let, for sale or wanted, connected to {topic}",
        "an admission open advertisement for courses about {topic}, with fees, prizes and phone numbers",
        "an advertisement for holidays or travel connected to {topic}, with prices from and photos mentioned",
        "a job advertisement poster: we are hiring at {topic}, walk in interview",
        "a web page advertisement for an app or service for {topic}: try it free, customer voices, buttons",
    ],
    "budget": [
        "a yearly budget of {topic}: a table with items, planned and actual amounts and totals",
        "a household or personal monthly budget of someone who works at {topic}, income and expenses",
        "a budget for an event at {topic}: items, quantity, cost each, amount, total",
        "a project budget proposal for {topic}, with staff, equipment, travel and overheads",
        "a quarterly budget comparison of {topic}: budget, actual, difference, percent",
        "an estimate of costs for building work at {topic}, with materials and labour",
        "a budget request of a department of {topic} for next year, with reasons for each amount",
        "a cash flow plan of {topic} by month, with opening and closing balance",
        "a student club's income and spending plan for {topic}",
        "a grant budget for {topic} with years 1, 2 and 3 in columns",
    ],
    "invoice": [
        "a tax invoice from {topic}, with invoice number, bill to, items, quantity, rate, tax and total",
        "a hotel or restaurant bill connected to {topic}, with items, service charge and total",
        "a monthly phone, water or internet bill for {topic}, with meter or plan details and due date",
        "a shop receipt from {topic}: short lines, prices, cash, change, thank you",
        "an invoice of a self-employed person for work done at {topic}, with bank details",
        "a medical or repair bill connected to {topic}, with parts, labour and amount paid",
        "a school or course fee receipt of {topic}, with receipt number and amount in words",
        "a delivery bill of a wholesaler to {topic}, with codes, units and a balance due",
        "a subscription invoice for software used by {topic}, with period, seats and card details",
        "a taxi, train or courier bill connected to {topic}, with distance, fare and tax",
    ],
    "presentation": [
        "the text of eight slides about {topic}: each slide has a short title and three to five short bullets",
        "the slides of a student's project talk about {topic}: title, agenda, problem, method, results, thank you",
        "the slides of a sales talk for {topic}: big numbers, few words, next steps, contact",
        "the slides of a lesson about {topic}, with learning goals, examples and a quiz slide",
        "the slides of a quarterly review of {topic}: highlights, lowlights, numbers, outlook",
        "training slides for new staff at {topic}: do and don't, safety, who to call",
        "one single slide about {topic}: a title, a few bullets and a footer with page number and date",
        "the slides of a conference talk about {topic}, with motivation, related work, experiments, questions",
        "the slides of a public meeting about {topic}: background, options, timeline, how to take part",
        "the slides of a workshop about {topic}: activity, 10 minutes, share with your group, summary",
    ],
    "questionnaire": [
        "a customer satisfaction survey of {topic}, with scales from 1 to 5 and boxes to tick",
        "a survey for students or visitors about {topic}, multiple choice, with a few open questions",
        "a list of interview questions for a study about {topic}, with instructions for the interviewer",
        "a quiz or test paper about {topic}, with marks for each question and options a) to d)",
        "an employee survey at {topic}: strongly agree to strongly disagree",
        "a health or habits questionnaire connected to {topic}, how often in the last 4 weeks",
        "a market research survey about {topic}: age group, how did you hear about us, how likely",
        "a filled in questionnaire about {topic}, with each question followed by the answer",
        "a feedback form after a training at {topic}: what did you like, rate the speaker",
        "a checklist of yes or no questions that a supplier of {topic} has to answer",
    ],
    "specification": [
        "the technical data sheet of a machine or device used at {topic}: model, dimensions, weight, power, ratings",
        "a software requirements document for {topic}: functional requirements numbered FR-1, FR-2, constraints",
        "a product specification for a material or food used at {topic}: composition, limits, test methods",
        "the specification of an interface or protocol for software of {topic}: fields, types, error codes",
        "a tender specification for equipment for {topic}: shall comply with, tolerances, standards",
        "a data sheet of an electronic part: features, absolute maximum ratings, electrical characteristics, pins",
        "a label or back page with the technical details of a product used at {topic}",
        "a building or installation specification for {topic}: materials, workmanship, tests",
        "a table that compares the technical details of three models of a device for {topic}",
        "a quality specification sheet for a part made for {topic}: dimension, tolerance, method, revision",
    ],
}

TOPICS = """a school library; a dairy farm; a software startup; a public hospital; a bicycle shop; a solar power plant;
a railway station; a small bakery; a university chemistry lab; a cricket club; a textile factory; an animal shelter;
a city museum; a tea estate; an online clothes shop; a driving school; a fish market; a wind farm; a children's theatre;
a call centre; a flower shop; a road building project; a yoga studio; an airport; a coffee roaster; a drone maker;
a housing society; a public swimming pool; a mobile game; a rice mill; a dental clinic; a recycling plant; a music school;
a car rental; a bookshop; a fire station; a rainwater harvesting project; a robotics club; a village school; a furniture maker;
a weather station; a printing press; a jewellery shop; a food delivery app; a zoo; a cement works; a tourist office;
a blood bank; a film festival; a mushroom farm; a data centre; a taxi company; a paint shop; a pharmacy; a bus depot;
a kindergarten; a battery recycling start-up; a language school; a temple trust; a toy maker; a hostel; a courier company;
an electronics repair shop; a plant nursery; a tax office; a photo studio; an irrigation project; a banking app; a gym;
a sports stadium; a bridge repair; an eye clinic; a boat yard; a news app; a police station; a carpet weaver""".replace("\n", " ").split("; ")

PEOPLE = """Ananya Iyer; Rahul Deshmukh; Farah Khan; Vikram Reddy; Meera Nair; Suresh Babu; Lakshmi Prasad; Imran Sheikh;
Kavya Menon; Arjun Malhotra; Divya Joshi; Harpreet Singh; Emily Carter; James Whitfield; Olivia Brooks; Daniel Okafor;
Grace Mwangi; Thomas Keller; Sofia Marino; Lucas Almeida; Chen Wei; Yuki Tanaka; Hannah Lindqvist; Omar Haddad;
Priyanka Chatterjee; Naveen Kumar; Swathi Rao; Peter Novak; Ruth Adeyemi; Michael O'Brien""".replace("\n", " ").split("; ")

PLACES = """Hyderabad; Pune; Kochi; Jaipur; Visakhapatnam; Mysuru; Lucknow; Bengaluru; Chennai; Guwahati; Leeds; Bristol;
Austin, Texas; Portland, Oregon; Toronto; Nairobi; Singapore; Melbourne; Dublin; Cape Town""".replace("\n", " ").split("; ")

LENGTHS = {"short": ("60 to 120 words", 260), "medium": ("about 200 words", 420), "long": ("about 350 words", 700)}

# How the head of a printed or saved email looks in different programs
EMAIL_HEADS = [
    "Begin with these lines: From:, To:, Date:, Subject:.",
    "Begin like a page printed from Gmail: the subject, then the sender with the address in < >, the date and 'to me'.",
    "Begin with From:, Sent:, To:, Cc:, Subject: as Outlook prints it.",
]

PROMPT = """Write {what}.

Use these if names are needed: people {people}; place {place}; date {date}. Invent the rest: no placeholders such as [Name].
Length: {length}. Write only the words that stand in the document itself, exactly as they would come out of a PDF.
Plain text without Markdown, without ** or #, and without any comment before or after it.{extra}"""


def a_date(dice: random.Random) -> str:
    """A date of the last years, written in one of many ways."""
    day, month, year = dice.randint(1, 28), dice.randint(1, 12), dice.randint(2016, 2026)
    names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
    name = names[month - 1]
    return dice.choice([f"{day} {name} {year}", f"{name} {day}, {year}", f"{day:02}/{month:02}/{year}",
                        f"{day:02}-{name[:3]}-{year}", f"{year}-{month:02}-{day:02}"])


def plan(each: int) -> list:
    """What to write, in an order that covers every type equally whenever it is stopped."""
    todo = []
    for number in range(each):
        for name, kinds in KINDS.items():
            dice = random.Random(f"{name} {number}")
            kind = number % len(kinds)
            length, limit = LENGTHS[dice.choice(["short", "medium", "medium", "long"])]
            extra = "\n" + dice.choice(EMAIL_HEADS) if name == "Email" else ""
            prompt = PROMPT.format(
                what=kinds[kind].format(topic=dice.choice(TOPICS)), people=" and ".join(dice.sample(PEOPLE, 2)),
                place=dice.choice(PLACES), date=a_date(dice), length=length, extra=extra)
            todo.append({"id": f"{name}-{number}", "type": name, "kind": kind,
                         "part": "val" if kind >= len(kinds) - HELD_OUT else "train", "prompt": prompt, "limit": limit})
    return todo


def clean(text: str) -> str:
    """Remove the Markdown that the model adds although it was told not to."""
    text = re.sub(r"^\s*```.*$", "", text, flags=re.M)
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"^\s{0,3}#+\s*", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*\|?[ \t:|-]{6,}\|?[ \t]*\n", "", text, flags=re.M)  # the line under a table's head
    text = re.sub(r"^[ \t]*\|[ \t]*|[ \t]*\|[ \t]*$", "", text, flags=re.M)
    text = re.sub(r"[ \t]*\|[ \t]*", "   ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def write(job: dict, url: str) -> dict:
    """Let the model write one document."""
    body = {"model": MODEL, "prompt": job["prompt"], "stream": False, "keep_alive": "5m",
            "options": {"temperature": 0.9, "num_predict": job["limit"], "num_ctx": 2048,
                        "seed": random.Random(job["id"]).randrange(10 ** 6)}}
    request = urllib.request.Request(f"{url}/api/generate", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as answer:
        text = clean(json.load(answer)["response"])
    return {"id": job["id"], "type": job["type"], "kind": job["kind"], "part": job["part"], "text": text}


# ---------------------------------------------------------------------------
# Making the documents harder: front pages, later pages and badly read scans
# ---------------------------------------------------------------------------

SUBJECTS = """Smart Attendance System; Crop Yield Prediction; Water Quality Monitoring; Hospital Management System;
Traffic Sign Detection; Energy Use in Public Buildings; Waste Sorting with Sensors; Student Mental Health; Online Voting;
Low Cost Air Filters; Fraud Detection in Card Payments; Rural Road Safety; Voice Assistant for Farmers; Library Automation;
Solar Dryer for Fruits; Face Mask Detection; Reading Habits of Children; Leak Detection in Pipelines; Urban Heat;
Chatbot for Admissions; Noise near Schools; Medicine Reminder App; Flood Early Warning; Supply Chain Tracking""".replace("\n", " ").split("; ")
COLLEGES = """Sunrise Institute of Technology; Green Valley Engineering College; National College of Science; Riverside University;
Lakeview Institute of Management; St. Mary's College; Northern Technical University; City College of Engineering""".replace("\n", " ").split("; ")
BRANCHES = """Computer Science and Engineering; Electronics and Communication; Civil Engineering; Information Technology;
Mechanical Engineering; Environmental Science; Business Administration; Data Science""".replace("\n", " ").split("; ")


def _names(dice: random.Random, count: int) -> list:
    """Students as they stand on a title page, some with a roll number."""
    year, branch = dice.randint(17, 26), dice.choice(["CS", "EC", "05", "12", "IT"])
    numbered = dice.random() < 0.6
    return [name + (f"    {year}{dice.choice('ABKRV')}{dice.randint(1, 9)}1A{branch}{dice.randint(10, 99)}" if numbered else "")
            for name in dice.sample(PEOPLE, count)]


def _contents(dice: random.Random) -> str:
    """A table of contents."""
    parts = ["Introduction", "Literature Survey", "Existing System", "Proposed System", "Requirements", "Methodology",
             "System Design", "Implementation", "Results and Discussion", "Testing", "Conclusion", "Future Scope", "References"]
    keep, page, lines = sorted(dice.sample(range(len(parts)), dice.randint(6, 11))), 1, [dice.choice(["CONTENTS", "Table of Contents", "INDEX"])]
    for number, i in enumerate(keep, 1):
        lines.append(f"{number}. {parts[i]} {dice.choice(['.....', '', '........'])} {page}")
        page += dice.randint(1, 9)
    return "\n".join(lines)


def front_pages(name: str, dice: random.Random) -> list:
    """The pages before the real text, as people put them on long documents. [] if the type has none."""
    title, college, branch = dice.choice(SUBJECTS), dice.choice(COLLEGES), dice.choice(BRANCHES)
    guide, date, place = dice.choice(PEOPLE), a_date(dice), dice.choice(PLACES)
    students = _names(dice, dice.randint(1, 4))
    if name == "Report":
        if dice.random() < 0.35:  # a company or an office
            return [f"{title.upper()}\n\n{dice.choice(['Annual Report', 'Final Report', 'Technical Report No. ' + str(dice.randint(3, 99)), 'Project Completion Report'])}\n\n"
                    f"{date}\n\nPrepared by {guide}\nfor {college}, {place}", _contents(dice)][:dice.randint(1, 2)]
        degree = dice.choice(["Bachelor of Technology", "Bachelor of Engineering", "Master of Science", "Master of Business Administration"])
        kind = dice.choice(["A Project Report on", "A Mini Project Report on", "Project Documentation", "A Major Project Report",
                            "An Internship Report on", "A Dissertation on"])
        first = (f"{kind}\n\n{title.upper()}\n\nSubmitted in partial fulfilment of the requirements for the award of the degree of\n{degree}\nin\n"
                 f"{branch}\n\n{dice.choice(['By', 'Submitted by'])}\n" + "\n".join(students) +
                 f"\n\nUnder the {dice.choice(['guidance', 'esteemed guidance', 'supervision'])} of\n{guide}\n{dice.choice(['Assistant Professor', 'Associate Professor', 'Professor'])}\n\n"
                 f"Department of {branch}\n{college}\n{place}\n{date[-4:] if date[-4:].isdigit() else date[:4]}")
        certificate = (f"{college}\nDepartment of {branch}\n\nCERTIFICATE\n\nThis is to certify that the project entitled \"{title}\" is a bonafide work carried out by "
                       + ", ".join(students) + f" in partial fulfilment of the requirements for the degree of {degree} during the academic year.\n\n"
                       "Internal Guide          Head of the Department          External Examiner")
        thanks = (f"ACKNOWLEDGEMENT\n\nWe express our sincere gratitude to our guide {guide} for the constant support and encouragement. We thank the "
                  f"Head of the Department and the Principal of {college} for the facilities.\n\n" + "\n".join(students))
        declaration = (f"DECLARATION\n\nWe hereby declare that the work described in this report entitled \"{title}\" is original and has not been submitted "
                       "to any other university.\n\n" + "\n".join(students))
        rest = [page for page in (certificate, declaration, thanks, _contents(dice)) if dice.random() < 0.6]
        return [first, *rest]
    if name == "presentation":
        first = f"{title.upper() if dice.random() < 0.5 else title}\n\n" + dice.choice([
            "Presented by\n" + "\n".join(students) + f"\nGuide: {guide}\nDepartment of {branch}\n{college}",
            f"{dice.choice(PEOPLE)}\n{college}\n{date}", "Batch No. " + str(dice.randint(1, 20)) + "\n" + "\n".join(students) + f"\n{guide}"])
        agenda = dice.choice(["Agenda", "Outline", "Contents"]) + "\n" + "\n".join(
            dice.choice(["• ", "", "- "]) + part for part in ["Introduction", "Problem Statement", "Objectives", "Existing System", "Proposed System", "Results", "Conclusion"])
        return [first, agenda][:dice.randint(1, 2)]
    if name == "Scientific":
        authors = ", ".join(one.split("    ")[0] + str(i) for i, one in enumerate(students, 1))
        return [f"{dice.choice(['International Journal of Research in Engineering', 'Journal of Applied Studies', 'Proceedings of the National Conference'])}, "
                f"Vol. {dice.randint(1, 40)}, Issue {dice.randint(1, 12)}, {date[-4:]}\n\n{title}: {dice.choice(['A Study', 'An Approach Using Deep Learning', 'A Review', 'Evidence from ' + place])}\n\n"
                f"{authors}\n1 Department of {branch}, {college}, {place}\n{students[0].split()[0].lower()}@{college.split()[0].lower()}.edu"]
    if name == "specification":
        return [f"{title}\n{dice.choice(['Technical Specification', 'Software Requirements Specification', 'Product Specification'])}\nVersion {dice.randint(1, 4)}.{dice.randint(0, 9)}\n"
                f"{date}\n\nPrepared by: {guide}\nApproved by: {dice.choice(PEOPLE)}\n\nRevision   Date   Change\n1.0   {a_date(dice)}   First issue"]
    return []


def like_a_scan(text: str, dice: random.Random) -> str:
    """Spoil a text the way OCR does on a photo or a bad scan."""
    mixed = {"l": "1I|", "o": "0", "O": "0", "e": "c", "m": "rn", "S": "5", "i": "l;", "a": "o", "t": "f", "B": "8", "g": "9", ",": ".", "h": "b", "n": "ri"}
    much = dice.choice([0.01, 0.03, 0.06])
    letters = []
    for letter in text:
        luck = dice.random()
        if luck < much and letter in mixed:
            letter = dice.choice(mixed[letter])
        elif luck < much * 1.2:
            letter = ""
        elif luck < much * 1.35:
            letter += dice.choice([" ", ".", "-", "~", "_"])
        letters.append(letter)
    lines = [line for line in "".join(letters).split("\n") if dice.random() > much / 2]
    if dice.random() < 0.5:  # the edge of the table or the hand that holds the page
        lines.insert(0, dice.choice(["— ~", "| ; .", "ae", "= oS", ". a -"]))
    return "\n".join(lines)


def vary(name: str, text: str, dice: random.Random) -> str:
    """A new version of a practice document for each round of training."""
    front = front_pages(name, dice) if dice.random() < 0.4 else []
    if front:
        if dice.random() < 0.3:  # only the front pages, or some of them
            return "\n".join(front)
        text = "\n".join([*front[:dice.randint(1, len(front))], text])
    elif dice.random() < 0.2:  # a later page of the document
        lines = text.split("\n")
        text = "\n".join(lines[dice.randint(0, len(lines) // 2):])
    return like_a_scan(text, dice) if dice.random() < 0.3 else text


def read_practice(part: str, path: Path = FILE) -> list:
    """Return [(type, text), ...] of the practice documents for "train" or "val"."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [(row["type"], row["text"]) for row in rows if row["part"] == part and len(row["text"]) > 60]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--each", type=int, default=40, help="documents for each type")
    parser.add_argument("--at-once", type=int, default=3, help="how many are written at the same time")
    parser.add_argument("--url", default="http://localhost:11434", help="where Ollama runs")
    args = parser.parse_args()

    FILE.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if FILE.exists():
        with open(FILE, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [job for job in plan(args.each) if job["id"] not in done]
    print(f"{len(done)} documents are there already, {len(todo)} to write", flush=True)
    with open(FILE, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.at_once) as pool:
        waiting = [pool.submit(write, job, args.url) for job in todo]
        try:
            for number, one in enumerate(as_completed(waiting), 1):
                out.write(json.dumps(one.result(), ensure_ascii=False) + "\n")
                out.flush()
                if number % 25 == 0:
                    print(f"{number} of {len(todo)}", flush=True)
        except BaseException:
            for one in waiting:
                one.cancel()
            raise


if __name__ == "__main__":
    main()

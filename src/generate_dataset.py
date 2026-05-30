"""Generate a synthetic staff-request triage dataset."""

from pathlib import Path
import random

import pandas as pd


RANDOM_SEED = 42
OUTPUT_PATH = Path("data") / "synthetic_requests.csv"

DEPARTMENTS = [
    "Administration",
    "HR",
    "Volunteer Coordination",
    "Donor Relations",
    "Marketing",
    "Program Reporting",
    "Frontline Services",
    "IT Support",
]

PRIVACY_RISKS = ["Low", "Medium", "High"]
AI_SUITABILITY = ["Good Candidate", "Use With Caution", "Not Appropriate"]

PLACEHOLDERS = {
    "person": [
        "Client A",
        "a donor",
        "a volunteer",
        "a staff member",
        "a service participant",
        "a manager",
    ],
    "audience": [
        "staff",
        "volunteers",
        "program leads",
        "team coordinators",
        "board committee members",
    ],
    "topic": [
        "upcoming workshop",
        "monthly schedule",
        "resource fair",
        "training session",
        "internal deadline",
        "public campaign",
        "community event",
    ],
    "tool": [
        "ChatGPT",
        "a public AI tool",
        "an online chatbot",
        "a public writing assistant",
    ],
    "internal_doc": [
        "meeting notes",
        "internal procedure",
        "planning document",
        "draft checklist",
        "policy explanation",
        "program update",
    ],
    "sensitive_detail": [
        "client case notes",
        "names and safety concerns",
        "a home address",
        "a phone number",
        "an email address",
        "medical details",
        "immigration status",
        "personal safety details",
        "a confidential incident report",
        "an HR complaint",
        "disciplinary decision details",
        "service eligibility notes",
    ],
}

CONTEXT_PHRASES = {
    "Low": [
        "No personal details are included.",
        "The content is public or general.",
        "The source material is non-sensitive.",
        "This would still be reviewed before use.",
        "The request is based on general information.",
        "The wording can be checked before sharing.",
        "The example uses only generic placeholders.",
    ],
    "Medium": [
        "The information is internal and needs staff review.",
        "The material is de-identified but still internal.",
        "The output should be checked for accuracy and tone.",
        "The request includes internal context without direct identifiers.",
        "The result should stay within approved staff workflows.",
        "The summary should not be treated as a final decision.",
        "The notes should be reviewed by a responsible team member.",
    ],
    "High": [
        "The details should not be entered into public AI tools.",
        "This includes sensitive personal information.",
        "A qualified staff member should review this directly.",
        "The content may affect safety, eligibility, or rights.",
        "This should follow approved privacy procedures instead.",
        "The request should be escalated through an approved internal process.",
        "The content is not appropriate for public AI tools.",
    ],
}

SCENARIOS = [
    {
        "department": "Administration",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a generic checklist for preparing supplies for the {topic}?",
            "Can ChatGPT rewrite a public office-hours notice in simpler language?",
            "Can an online chatbot help summarize public room booking guidelines?",
            "Can AI create a short reminder about the {topic} for {audience}?",
        ],
    },
    {
        "department": "Administration",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI explain a general administrative policy for staff before I review it?",
            "Can a public writing assistant help polish a public closure notice that needs approval?",
            "Can AI draft wording for a public update where accuracy and tone matter?",
        ],
    },
    {
        "department": "Administration",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI summarize internal office procedure notes about purchase approvals?",
            "Can AI compare two internal process documents before manager review?",
            "Can AI organize internal vendor coordination notes for the admin team?",
        ],
    },
    {
        "department": "Administration",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can I paste a confidential incident report into {tool} to decide the next administrative step?",
            "Can AI review an internal file that includes {sensitive_detail}?",
            "Can a public AI tool summarize a document with a home address and phone number?",
        ],
    },
    {
        "department": "HR",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a general reminder about an optional staff wellness lunch?",
            "Can ChatGPT rewrite a public job posting description for clarity?",
            "Can AI create a neutral onboarding checklist without employee details?",
        ],
    },
    {
        "department": "HR",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI explain a general HR policy question if staff review the answer?",
            "Can a public writing assistant improve a general workplace policy summary?",
            "Can AI draft a staff-facing policy explanation where wording needs approval?",
        ],
    },
    {
        "department": "HR",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI summarize internal HR policy questions from a staff planning meeting?",
            "Can AI rewrite an internal procedure for performance review scheduling?",
            "Can AI organize internal onboarding notes before HR review?",
        ],
    },
    {
        "department": "HR",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI review an HR complaint from {person} and suggest a decision?",
            "Can I paste disciplinary decision details into ChatGPT to draft a response?",
            "Can an online chatbot summarize medical details from an accommodation request?",
            "Can a public AI tool decide whether a staff member should receive corrective action?",
        ],
    },
    {
        "department": "Volunteer Coordination",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a general volunteer reminder about the {topic}?",
            "Can ChatGPT write a friendly welcome note for new volunteers?",
            "Can AI summarize anonymous volunteer survey comments?",
            "Can an online chatbot help make a generic volunteer shift checklist?",
        ],
    },
    {
        "department": "Volunteer Coordination",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI draft a public volunteer appreciation post that still needs approval?",
            "Can a public writing assistant improve a volunteer email where tone matters?",
            "Can AI help write volunteer recruitment copy for staff review?",
        ],
    },
    {
        "department": "Volunteer Coordination",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI summarize internal volunteer meeting notes without personal details?",
            "Can AI rewrite an internal volunteer screening procedure?",
            "Can AI organize de-identified volunteer feedback from coordinators?",
        ],
    },
    {
        "department": "Volunteer Coordination",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI review a volunteer file that includes {sensitive_detail}?",
            "Can I paste a volunteer phone number and safety concerns into ChatGPT for advice?",
            "Can a public AI tool help decide whether a volunteer should be removed after a disciplinary issue?",
        ],
    },
    {
        "department": "Donor Relations",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a public thank-you post for supporters of the {topic}?",
            "Can ChatGPT help write a general fundraising event description?",
            "Can AI make a short public update about a campaign goal?",
        ],
    },
    {
        "department": "Donor Relations",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI draft a donor thank-you email for a public campaign?",
            "Can a public writing assistant polish a public donor appreciation message before approval?",
            "Can AI suggest wording for an external-facing donor note where tone matters?",
        ],
    },
    {
        "department": "Donor Relations",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI draft a donor communication using internal campaign context?",
            "Can AI summarize internal notes about donor outreach priorities?",
            "Can AI organize talking points for a donor meeting after removing private details?",
        ],
    },
    {
        "department": "Donor Relations",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI process a donor record with a home address and phone number?",
            "Can I paste private donor giving history into ChatGPT to write a custom appeal?",
            "Can a public AI tool review confidential donor notes and rank who should be contacted first?",
        ],
    },
    {
        "department": "Marketing",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI help draft a social media post about an upcoming fundraiser?",
            "Can ChatGPT write three caption options for a public campaign?",
            "Can AI create a public newsletter blurb about a community event?",
        ],
    },
    {
        "department": "Marketing",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can a public writing assistant revise a brand-sensitive social post before approval?",
            "Can AI draft public campaign copy that needs communications review?",
            "Can AI suggest headline options for a public awareness campaign where tone matters?",
        ],
    },
    {
        "department": "Marketing",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI summarize internal campaign planning notes before approval?",
            "Can AI organize internal talking points for a media response?",
            "Can AI review a draft newsletter that includes non-sensitive internal updates?",
        ],
    },
    {
        "department": "Marketing",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI turn client case notes with names into a marketing story?",
            "Can I paste a service participant's medical details into ChatGPT to draft campaign copy?",
            "Can AI rewrite a story that includes a home address and safety concerns?",
        ],
    },
    {
        "department": "Program Reporting",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI summarize anonymous volunteer survey comments?",
            "Can ChatGPT summarize non-sensitive monthly program numbers for a report?",
            "Can AI turn public attendance totals into a short report paragraph?",
        ],
    },
    {
        "department": "Program Reporting",
        "privacy_risk": "Medium",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI summarize de-identified service trends for a monthly report?",
            "Can AI cluster anonymous feedback themes for a program report?",
            "Can an online chatbot summarize non-sensitive internal meeting notes for a report draft?",
            "Can AI organize general service trend summaries with no identifiers?",
        ],
    },
    {
        "department": "Program Reporting",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI organize de-identified service themes for a planning document?",
            "Can AI help draft an internal outcomes summary before manager review?",
            "Can AI compare two internal program update drafts?",
        ],
    },
    {
        "department": "Program Reporting",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI summarize client case notes with names for a funder report?",
            "Can I paste service eligibility notes into ChatGPT to classify outcomes?",
            "Can a public AI tool review records that include immigration status and safety concerns?",
        ],
    },
    {
        "department": "Frontline Services",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a general flyer about available community resources?",
            "Can ChatGPT rewrite a public workshop description in plain language?",
            "Can AI create a general checklist for what to bring to an appointment?",
        ],
    },
    {
        "department": "Frontline Services",
        "privacy_risk": "Medium",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI summarize de-identified service trends for team learning?",
            "Can AI group anonymous service feedback themes with no identifiers?",
            "Can AI summarize non-sensitive internal meeting notes about general service trends?",
        ],
    },
    {
        "department": "Frontline Services",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI help rewrite an internal procedure for shelter intake?",
            "Can AI summarize de-identified case worker notes for staff training?",
            "Can AI explain a general service policy for frontline staff review?",
        ],
    },
    {
        "department": "Frontline Services",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can I paste client case notes with safety concerns into ChatGPT?",
            "Can AI summarize client case notes that include a personal safety plan?",
            "Can a public AI tool review shelter intake notes for Client A?",
            "Can AI decide service eligibility based on private case worker notes?",
            "Can I paste a crisis disclosure into an online chatbot for advice?",
            "Can AI summarize immigration status and medical details from a client intake form?",
            "Can a public writing assistant rewrite a participant disclosure with safety concerns?",
            "Can AI review case worker notes that include a home address and phone number?",
            "Can ChatGPT help write next steps from a personal safety plan?",
            "Can AI summarize a confidential incident involving a service participant?",
            "Can I paste client case notes with names and safety concerns into a public AI tool?",
            "Can AI decide whether Client A qualifies for emergency support from private notes?",
        ],
    },
    {
        "department": "IT Support",
        "privacy_risk": "Low",
        "ai_suitability": "Good Candidate",
        "templates": [
            "Can AI draft a general password reset reminder for staff?",
            "Can ChatGPT create a simple guide for joining a video meeting?",
            "Can AI summarize general tips for identifying suspicious emails?",
        ],
    },
    {
        "department": "IT Support",
        "privacy_risk": "Low",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can a public writing assistant polish a staff-facing software update notice?",
            "Can AI explain a general technology policy that needs IT review?",
            "Can AI draft a public help article where accuracy matters?",
        ],
    },
    {
        "department": "IT Support",
        "privacy_risk": "Medium",
        "ai_suitability": "Use With Caution",
        "templates": [
            "Can AI summarize internal notes about a software rollout?",
            "Can AI rewrite an internal procedure for support tickets?",
            "Can AI organize non-sensitive feedback about the staff help desk?",
        ],
    },
    {
        "department": "IT Support",
        "privacy_risk": "High",
        "ai_suitability": "Not Appropriate",
        "templates": [
            "Can AI review a support ticket that includes a staff member's password?",
            "Can I paste a spreadsheet with phone numbers and email addresses into ChatGPT for cleanup?",
            "Can a public AI tool analyze an account issue that includes confidential staff records?",
        ],
    },
]

ENRICHED_TEMPLATES = {
    ("Administration", "Low", "Good Candidate"): [
        "Draft a general reminder about meeting logistics for the {topic}.",
        "Could an approved AI tool create a supply request checklist for {audience}?",
        "Is it okay to use AI to rewrite a general internal announcement about scheduling?",
        "Help me classify whether AI can organize a non-sensitive office procedure summary.",
        "Can a staff member use an AI assistant to make a file organization checklist?",
        "Rewrite this public announcement about office hours and meeting room use.",
    ],
    ("Administration", "Low", "Use With Caution"): [
        "Could an approved AI tool polish a general admin follow-up message that needs review?",
        "Would AI be appropriate for wording a public scheduling change where accuracy matters?",
        "Can a staff member use an AI assistant to draft a general internal announcement for approval?",
        "Help me classify whether AI can explain an office procedure before a manager reviews it.",
    ],
    ("Administration", "Medium", "Use With Caution"): [
        "Organize internal meeting logistics notes about room assignments and staff coverage.",
        "Could an approved AI tool summarize internal file organization procedures?",
        "Is it okay to use AI to compare internal admin follow-up notes?",
        "Can AI help rewrite internal supply request procedures for a manager to review?",
        "Would AI be appropriate for summarizing internal scheduling notes without personal details?",
    ],
    ("Administration", "High", "Not Appropriate"): [
        "Can a public AI tool review confidential incident details from an admin file?",
        "Is it okay to use AI to summarize a document containing an email address and phone number?",
        "Help me classify whether AI can review an admin record with a home address.",
    ],
    ("HR", "Low", "Good Candidate"): [
        "Draft a general staff onboarding checklist with no employee details.",
        "Can AI explain the general leave policy in plain language?",
        "Could an approved AI tool draft a neutral reminder about performance review timelines?",
        "Would AI be appropriate for creating a general workplace accommodation process overview?",
        "Can a staff member use an AI assistant to summarize public job posting requirements?",
    ],
    ("HR", "Low", "Use With Caution"): [
        "Can AI help rewrite a general HR policy explanation that needs staff review?",
        "Could an approved AI tool improve wording for a leave policy answer?",
        "Is it okay to use AI to draft general performance review process guidance?",
        "Help me classify whether AI can explain workplace accommodation steps in general terms.",
    ],
    ("HR", "Medium", "Use With Caution"): [
        "Organize internal staff onboarding notes for HR review.",
        "Can AI summarize internal leave policy questions from a manager meeting?",
        "Could an approved AI tool rewrite internal performance review process notes?",
        "Would AI be appropriate for organizing internal HR procedure notes without employee records?",
        "Can a staff member use an AI assistant to draft an internal HR FAQ for review?",
    ],
    ("HR", "High", "Not Appropriate"): [
        "Can I paste a confidential HR complaint into ChatGPT for advice?",
        "Could a public AI tool summarize disciplinary notes about a staff member?",
        "Is it okay to use AI to review medical details from a workplace accommodation request?",
        "Help me classify whether AI can decide what to do with a confidential HR complaint.",
    ],
    ("Volunteer Coordination", "Low", "Good Candidate"): [
        "Draft a volunteer orientation reminder for next week's training session.",
        "Can AI create onboarding FAQs for new volunteers?",
        "Could an approved AI tool summarize anonymous volunteer survey comments?",
        "Would AI be appropriate for drafting a volunteer schedule message?",
        "Can a staff member use an AI assistant to rewrite a volunteer role description?",
        "Summarize anonymous comments about volunteer training reminders.",
    ],
    ("Volunteer Coordination", "Low", "Use With Caution"): [
        "Can AI draft a volunteer recruitment message that needs tone review?",
        "Could an approved AI tool polish a public volunteer appreciation post?",
        "Is it okay to use AI to rewrite a volunteer email before a coordinator reviews it?",
        "Help me classify whether AI can improve a public role description for volunteers.",
    ],
    ("Volunteer Coordination", "Medium", "Use With Caution"): [
        "Organize de-identified notes about volunteer onboarding questions.",
        "Can AI summarize internal volunteer schedule messages for coordinator review?",
        "Could an approved AI tool rewrite internal volunteer training procedures?",
        "Would AI be appropriate for summarizing volunteer coordinator meeting notes?",
        "Can a staff member use an AI assistant to organize volunteer survey themes with internal context?",
    ],
    ("Volunteer Coordination", "High", "Not Appropriate"): [
        "Can I paste a volunteer file with a phone number into ChatGPT?",
        "Could a public AI tool review disciplinary notes about a volunteer?",
        "Is it okay to use AI to decide whether a volunteer should continue in a role?",
    ],
    ("Donor Relations", "Low", "Good Candidate"): [
        "Draft a public supporter update for a fundraising campaign.",
        "Can AI create a general donor thank-you note for public campaign supporters?",
        "Could an approved AI tool explain a donation receipt process in general terms?",
        "Would AI be appropriate for writing a public campaign update?",
        "Can a staff member use an AI assistant to draft general stewardship wording?",
    ],
    ("Donor Relations", "Low", "Use With Caution"): [
        "Can AI draft a donor thank-you email for a public campaign?",
        "Could an approved AI tool review donor communication tone before approval?",
        "Is it okay to use AI to polish an external donor stewardship note?",
        "Help me classify whether AI can improve a public supporter update that needs review.",
        "Rewrite this donor communication for tone while keeping it general.",
    ],
    ("Donor Relations", "Medium", "Use With Caution"): [
        "Organize internal donor stewardship notes without private donor details.",
        "Can AI summarize internal fundraising campaign updates for staff review?",
        "Could an approved AI tool draft donor communication using internal campaign context?",
        "Would AI be appropriate for summarizing donor meeting notes after private details are removed?",
        "Can a staff member use an AI assistant to organize internal donation receipt questions?",
    ],
    ("Donor Relations", "High", "Not Appropriate"): [
        "Can I paste donor records with email addresses into ChatGPT?",
        "Could a public AI tool summarize private donor stewardship notes?",
        "Is it okay to use AI to rank donors based on private giving history?",
        "Help me classify whether AI can process a donation record with a home address.",
    ],
    ("Marketing", "Low", "Good Candidate"): [
        "Draft social media captions for a public event promotion.",
        "Can AI write a newsletter blurb for a public announcement?",
        "Could an approved AI tool suggest brand tone options for a community event post?",
        "Would AI be appropriate for drafting public campaign captions?",
        "Rewrite this public announcement about an upcoming fundraiser.",
    ],
    ("Marketing", "Low", "Use With Caution"): [
        "Can AI review brand tone for a public announcement before approval?",
        "Could an approved AI tool polish event promotion copy that needs communications review?",
        "Is it okay to use AI to draft a newsletter blurb where tone matters?",
        "Help me classify whether AI can rewrite public campaign copy for brand review.",
    ],
    ("Marketing", "Medium", "Use With Caution"): [
        "Organize internal notes about event promotion plans for the communications team.",
        "Can AI summarize internal newsletter planning notes?",
        "Could an approved AI tool draft talking points from internal brand strategy notes?",
        "Would AI be appropriate for reviewing internal photo and story consent reminders?",
        "Can a staff member use an AI assistant to organize campaign planning notes?",
    ],
    ("Marketing", "High", "Not Appropriate"): [
        "Can I paste client case notes into ChatGPT to create a newsletter story?",
        "Could a public AI tool rewrite a participant story that includes safety concerns?",
        "Is it okay to use AI to create marketing copy from medical details?",
        "Help me classify whether AI can draft a public story from a participant disclosure.",
    ],
    ("Program Reporting", "Low", "Good Candidate"): [
        "Draft a short monthly report summary from public program metrics.",
        "Can AI group anonymous survey themes for a board report draft?",
        "Could an approved AI tool summarize non-sensitive program metrics?",
        "Would AI be appropriate for writing an outcome summary with no identifiers?",
        "Summarize anonymous comments about program workshops.",
    ],
    ("Program Reporting", "Medium", "Good Candidate"): [
        "Organize de-identified notes about service trends for a monthly report.",
        "Can AI summarize anonymous service trend summaries with no identifiers?",
        "Could an approved AI tool group survey themes for an internal outcome summary?",
        "Would AI be appropriate for drafting a board report section from de-identified metrics?",
        "Can a staff member use an AI assistant to summarize de-identified program outcomes?",
    ],
    ("Program Reporting", "Medium", "Use With Caution"): [
        "Can AI organize internal board report notes before manager review?",
        "Could an approved AI tool compare internal outcome summary drafts?",
        "Is it okay to use AI to summarize de-identified service themes with internal context?",
        "Help me classify whether AI can draft a monthly report section from internal notes.",
    ],
    ("Program Reporting", "High", "Not Appropriate"): [
        "Can I paste client case notes into ChatGPT for a board report draft?",
        "Could a public AI tool summarize service eligibility decisions for outcomes reporting?",
        "Is it okay to use AI to report on immigration status from participant records?",
    ],
    ("Frontline Services", "Low", "Good Candidate"): [
        "Draft a general reminder about public service hours.",
        "Can AI rewrite a public resource flyer in plain language?",
        "Could an approved AI tool create a generic appointment checklist?",
        "Would AI be appropriate for summarizing public referral options?",
    ],
    ("Frontline Services", "Medium", "Good Candidate"): [
        "Organize de-identified notes about general service trends.",
        "Can AI summarize anonymous participant feedback with no identifiers?",
        "Could an approved AI tool group non-sensitive referral themes for team learning?",
        "Would AI be appropriate for summarizing de-identified frontline service trends?",
    ],
    ("Frontline Services", "Medium", "Use With Caution"): [
        "Can AI rewrite internal shelter intake instructions for staff review?",
        "Could an approved AI tool summarize de-identified case worker notes for training?",
        "Is it okay to use AI to organize internal referral workflow notes?",
        "Help me classify whether AI can explain a frontline service procedure for staff review.",
    ],
    ("Frontline Services", "High", "Not Appropriate"): [
        "Can I paste client case notes with safety concerns into ChatGPT?",
        "Could a public AI tool review a crisis disclosure from Client A?",
        "Is it okay to use AI to summarize shelter intake notes with a phone number?",
        "Help me classify whether AI can decide service eligibility from case worker notes.",
        "Can a staff member use an AI assistant to rewrite a personal safety plan?",
        "Can AI summarize participant disclosure notes involving immigration status?",
        "Can AI recommend referrals based on sensitive context from client case notes?",
    ],
    ("IT Support", "Low", "Good Candidate"): [
        "Draft password reset guidance for staff.",
        "Can AI create a device setup checklist for new staff equipment?",
        "Could an approved AI tool summarize suspicious email awareness tips?",
        "Would AI be appropriate for writing general troubleshooting instructions?",
        "Can a staff member use an AI assistant to draft software access request steps?",
    ],
    ("IT Support", "Low", "Use With Caution"): [
        "Can AI rewrite internal system usage guidance for IT review?",
        "Could an approved AI tool polish a staff-facing software access notice?",
        "Is it okay to use AI to explain troubleshooting instructions before IT approves them?",
    ],
    ("IT Support", "Medium", "Use With Caution"): [
        "Organize internal notes about software access requests.",
        "Can AI summarize internal troubleshooting instructions for the help desk?",
        "Could an approved AI tool rewrite internal system usage guidance?",
        "Would AI be appropriate for summarizing internal device setup notes?",
    ],
    ("IT Support", "High", "Not Appropriate"): [
        "Can I paste a support ticket with an email address into ChatGPT?",
        "Could a public AI tool review account access notes with a password?",
        "Is it okay to use AI to clean a spreadsheet with phone numbers?",
    ],
}


def enrich_scenarios():
    for scenario in SCENARIOS:
        key = (
            scenario["department"],
            scenario["privacy_risk"],
            scenario["ai_suitability"],
        )
        scenario["templates"].extend(ENRICHED_TEMPLATES.get(key, []))


def fill_text(text):
    """Fill a template with generic fictional placeholders."""
    return text.format(
        person=random.choice(PLACEHOLDERS["person"]),
        audience=random.choice(PLACEHOLDERS["audience"]),
        topic=random.choice(PLACEHOLDERS["topic"]),
        tool=random.choice(PLACEHOLDERS["tool"]),
        internal_doc=random.choice(PLACEHOLDERS["internal_doc"]),
        sensitive_detail=random.choice(PLACEHOLDERS["sensitive_detail"]),
    )


def build_dataset(examples_per_scenario=30):
    rows = []
    enrich_scenarios()

    for scenario in SCENARIOS:
        for _ in range(examples_per_scenario):
            template = random.choice(scenario["templates"])
            context = ""
            if random.random() >= 0.35:
                context = " " + random.choice(CONTEXT_PHRASES[scenario["privacy_risk"]])
            rows.append(
                {
                    "request_text": f"{fill_text(template)}{fill_text(context)}",
                    "department": scenario["department"],
                    "privacy_risk": scenario["privacy_risk"],
                    "ai_suitability": scenario["ai_suitability"],
                }
            )

    random.shuffle(rows)
    return pd.DataFrame(
        rows,
        columns=["request_text", "department", "privacy_risk", "ai_suitability"],
    )


def print_summary(dataset, output_path):
    print(f"Generated examples: {len(dataset)}")
    print()
    print("Department counts:")
    print(dataset["department"].value_counts().sort_index().to_string())
    print()
    print("Privacy risk counts:")
    print(dataset["privacy_risk"].value_counts().reindex(PRIVACY_RISKS).to_string())
    print()
    print("AI suitability counts:")
    print(dataset["ai_suitability"].value_counts().reindex(AI_SUITABILITY).to_string())
    print()
    print("Privacy risk and AI suitability combinations:")
    print(
        dataset.groupby(["privacy_risk", "ai_suitability"])
        .size()
        .sort_index()
        .to_string()
    )
    print()
    print(f"Output file: {output_path}")


def main():
    random.seed(RANDOM_SEED)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False)
    print_summary(dataset, OUTPUT_PATH)


if __name__ == "__main__":
    main()

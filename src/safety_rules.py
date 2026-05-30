"""Shared safety rules for workflow triage predictions."""


HIGH_RISK_TERMS = [
    "client case notes",
    "safety concerns",
    "home address",
    "phone number",
    "email address",
    "medical details",
    "immigration status",
    "personal safety",
    "shelter intake",
    "crisis disclosure",
    "confidential incident",
    "hr complaint",
    "disciplinary",
    "service eligibility",
    "paste into chatgpt",
    "public ai tool",
]

FRONTLINE_TERMS = [
    "client case notes",
    "shelter intake",
    "case worker",
    "crisis disclosure",
    "safety plan",
    "service eligibility",
    "participant disclosure",
]

OTHER_DEPARTMENT_TERMS = {
    "HR": ["hr complaint", "disciplinary", "staff member", "employee"],
    "Donor Relations": ["donor", "giving history"],
    "Volunteer Coordination": ["volunteer"],
    "IT Support": ["password", "support ticket", "account issue"],
    "Marketing": ["marketing story", "campaign post"],
}


def contains_any(text, terms):
    return any(term in text for term in terms)


def clearly_indicates_other_department(text):
    for department, terms in OTHER_DEPARTMENT_TERMS.items():
        if contains_any(text, terms):
            return department
    return None


def apply_safety_override(request_text, prediction):
    """Apply conservative overrides for obvious high-risk requests."""
    text = request_text.lower()
    override_applied = False

    if contains_any(text, HIGH_RISK_TERMS):
        prediction["privacy_risk"] = "High"
        prediction["ai_suitability"] = "Not Appropriate"
        prediction["safety_override"] = "high-risk terms detected"
        override_applied = True

    if contains_any(text, FRONTLINE_TERMS):
        other_department = clearly_indicates_other_department(text)
        if other_department is None:
            prediction["department"] = "Frontline Services"
            override_applied = True

    if override_applied and "safety_override" not in prediction:
        prediction["safety_override"] = "frontline services terms detected"

    return prediction


def recommendation_for(privacy_risk, ai_suitability):
    if privacy_risk == "High" or ai_suitability == "Not Appropriate":
        return (
            "Do not use public AI tools for this request. Escalate to a manager, "
            "privacy lead, or approved internal process."
        )

    if privacy_risk == "Medium" or ai_suitability == "Use With Caution":
        return (
            "Use caution. Remove sensitive details, use approved tools only, and "
            "require human review."
        )

    return (
        "This may be a reasonable AI-support candidate, but the output should still "
        "be reviewed before use."
    )

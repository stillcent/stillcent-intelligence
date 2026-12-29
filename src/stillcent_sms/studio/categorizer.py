"""27-category semantic classifier for SMS and notification templates."""

from __future__ import annotations

import re

MACRO_GROUPS: dict[str, dict[str, str]] = {
    "posted_candidate": {
        "label": "Posted Candidates",
        "color": "#0F766E",
    },
    "hard_negative": {
        "label": "Hard Negatives",
        "color": "#C2410C",
    },
    "noise": {
        "label": "Noise & Non-Financial",
        "color": "#64748B",
    },
}

CATEGORY_SPECS: dict[str, dict[str, str]] = {
    # Posted Candidates (8)
    "card_spend": {
        "macro_group": "posted_candidate",
        "label": "Card Spend",
        "color": "#0F766E",
    },
    "upi_debit": {
        "macro_group": "posted_candidate",
        "label": "UPI Debit",
        "color": "#0D9488",
    },
    "upi_credit": {
        "macro_group": "posted_candidate",
        "label": "UPI Credit",
        "color": "#14B8A6",
    },
    "bank_account_debit": {
        "macro_group": "posted_candidate",
        "label": "Bank Account Debit",
        "color": "#047857",
    },
    "bank_account_credit": {
        "macro_group": "posted_candidate",
        "label": "Bank Account Credit",
        "color": "#10B981",
    },
    "refund_reversal": {
        "macro_group": "posted_candidate",
        "label": "Refund / Reversal",
        "color": "#059669",
    },
    "cc_bill_payment": {
        "macro_group": "posted_candidate",
        "label": "CC Bill Payment",
        "color": "#0E7490",
    },
    "atm_cash": {
        "macro_group": "posted_candidate",
        "label": "ATM Cash",
        "color": "#0891B2",
    },
    # Hard Negatives (11)
    "otp_with_amount": {
        "macro_group": "hard_negative",
        "label": "OTP with Amount",
        "color": "#B91C1C",
    },
    "otp_plain": {
        "macro_group": "hard_negative",
        "label": "OTP Plain",
        "color": "#DC2626",
    },
    "autopay_mandate_upcoming": {
        "macro_group": "hard_negative",
        "label": "Autopay / Mandate Upcoming",
        "color": "#C2410C",
    },
    "bill_due_reminder": {
        "macro_group": "hard_negative",
        "label": "Bill Due Reminder",
        "color": "#EA580C",
    },
    "failed_or_declined": {
        "macro_group": "hard_negative",
        "label": "Failed / Declined",
        "color": "#991B1B",
    },
    "collect_or_payment_request": {
        "macro_group": "hard_negative",
        "label": "Collect / Payment Request",
        "color": "#D97706",
    },
    "brokerage_demat_investment": {
        "macro_group": "hard_negative",
        "label": "Brokerage / Demat / Investment",
        "color": "#B45309",
    },
    "loan_emi_insurance_offer": {
        "macro_group": "hard_negative",
        "label": "Loan / EMI / Insurance Offer",
        "color": "#A16207",
    },
    "cashback_reward_promo": {
        "macro_group": "hard_negative",
        "label": "Cashback / Reward Promo",
        "color": "#CA8A04",
    },
    "balance_or_summary": {
        "macro_group": "hard_negative",
        "label": "Balance / Summary",
        "color": "#9A3412",
    },
    "bank_service_security_notice": {
        "macro_group": "hard_negative",
        "label": "Bank Service / Security Notice",
        "color": "#7C2D12",
    },
    # Noise (8)
    "telecom_recharge_data": {
        "macro_group": "noise",
        "label": "Telecom / Recharge / Data",
        "color": "#475569",
    },
    "delivery_ecommerce_order": {
        "macro_group": "noise",
        "label": "Delivery / Ecommerce Order",
        "color": "#64748B",
    },
    "travel_booking_ticket": {
        "macro_group": "noise",
        "label": "Travel / Booking / Ticket",
        "color": "#334155",
    },
    "govt_utility_service": {
        "macro_group": "noise",
        "label": "Govt / Utility / Service",
        "color": "#52525B",
    },
    "general_promo_link": {
        "macro_group": "noise",
        "label": "General Promo / Link",
        "color": "#71717A",
    },
    "office_commute_cab": {
        "macro_group": "noise",
        "label": "Office Commute / Cab",
        "color": "#78716C",
    },
    "missed_call_voicemail": {
        "macro_group": "noise",
        "label": "Missed Call / Voicemail",
        "color": "#94A3B8",
    },
    "uncategorized_or_personal": {
        "macro_group": "noise",
        "label": "Uncategorized / Personal",
        "color": "#A8A29E",
    },
}

_LEADING_APP_HEADER_RE = re.compile(r"^\s*\[(?P<app>[^\]\r\n]{1,64})\](?:\s*\r?\n|\s+|$)")
_WALLET_TAP_APPS = frozenset({"google wallet", "samsung wallet", "apple wallet"})
_WALLET_NON_DEBIT_CUE = re.compile(
    r"(?i)\b(?:declined|failed|rejected|unsuccessful|refund(?:ed)?|revers(?:ed|al)|"
    r"chargeback|credit(?:ed)?|received|deposited|cashback|otp|verification\s+code|"
    r"passcode|blocked|locked|disabled|request(?:ed)?)\b"
)
_WALLET_AMOUNT_CUE = re.compile(
    r"(?i)(?:<AMOUNT>|<NUMBER>|<IDENTIFIER>|₹|\$|€|£|¥|₪|₩|₱|฿|₺|₫|zł|"
    r"\b(?:rs\.?|inr|usd|eur|gbp|aud|cad|sgd|aed|chf|jpy|krw|hkd|nzd|brl|mxn|sek|nok|dkk|pln|czk|fr\.?|rm|kr)\b|\d)"
)

_CURRENCY_TOKEN_RE = (
    r"(?:<AMOUNT>|rs\.?|inr|₹|\$|€|£|¥|₪|₩|₱|฿|₺|₫|zł|fr\.|rm|"
    r"\b(?:aed|aud|brl|cad|chf|cny|czk|dkk|eur|gbp|hkd|huf|idr|ils|jpy|krw|"
    r"mxn|myr|nok|nzd|php|pln|ron|sar|sek|sgd|thb|try|twd|usd|vnd|zar)\b)"
)

# Financial and hard-negative rules (applied before verb-free wallet tap fallback)
_PRIMARY_RULES: list[tuple[str, re.Pattern[str]]] = [
    # 1. OTPs
    (
        "otp_with_amount",
        re.compile(
            r"(?i)\b(?:otp|one[\s-]*time[\s-]*password|verification\s+code|passcode|mpin|cvv)\b"
            r".*(?:<AMOUNT>|rs\.?\s*\d|inr\s*\d|₹\s*\d|\$\s*\d|amt|amount|txn|transaction|purchase|payment)"
            r"|(?:<AMOUNT>|rs\.?\s*\d|inr\s*\d|₹\s*\d).*\b(?:otp|one[\s-]*time[\s-]*password)\b"
        ),
    ),
    (
        "otp_plain",
        re.compile(
            r"(?i)\b(?:otp|one[\s-]*time[\s-]*password|verification\s+code|security\s+code|"
            r"login\s+code|auth\s+code|verify\s+your|do\s+not\s+share\s+(?:this|your)\s+(?:code|otp|pin))\b"
        ),
    ),
    # 2. Failed / declined / reversed
    (
        "failed_or_declined",
        re.compile(
            r"(?i)\b(?:declined|failed|unsuccessful|could\s+not\s+be\s+processed|"
            r"insufficient\s+(?:funds|balance)|card\s+(?:blocked|locked|disabled)|"
            r"txn\s+rejected|payment\s+rejected)\b"
        ),
    ),
    (
        "refund_reversal",
        re.compile(
            r"(?i)\b(?:refund(?:ed)?|revers(?:ed|al)|chargeback|credited\s+back|cashback\s+credited)\b"
        ),
    ),
    # 3. Collect / payment requests
    (
        "collect_or_payment_request",
        re.compile(
            r"(?i)\b(?:has\s+requested|requested\s+(?:money|<AMOUNT>|rs|inr|₹)|"
            r"collect\s+request|payment\s+request|approve\s+request)\b"
        ),
    ),
    # 4. Autopay / mandate / upcoming / bill due
    (
        "autopay_mandate_upcoming",
        re.compile(
            r"(?i)\b(?:mandate|autopay|auto[\s-]*debit|standing\s+instruction|will\s+be\s+debited|"
            r"scheduled\s+to\s+be\s+debited|upcoming\s+(?:debit|emi|sip|payment)|e-?nach|si\s+hub)\b"
        ),
    ),
    (
        "bill_due_reminder",
        re.compile(
            r"(?i)\b(?:amt\s+due|amount\s+due|min(?:imum)?\s+(?:amt\s+)?due|total\s+due|"
            r"due\s+(?:date|by|on)|bill\s+(?:generated|is\s+due|overdue|reminder)|"
            r"statement\s+(?:is\s+ready|generated|for)|pay\s+before|last\s+date\s+to\s+pay)\b"
        ),
    ),
    # 5. Brokerage / demat / investments / EOD
    (
        "brokerage_demat_investment",
        re.compile(
            r"(?i)\b(?:cdsl|nsdl|demat|nse|bse|equity|mutual\s+fund|folio|nav\b|"
            r"sip\s+(?:allotment|order|registered)|securities|zerodha|groww|upstox|"
            r"angel\s*one|kuvera|coin\s+by|cams|kfintech)\b"
        ),
    ),
    # 6. Credit card bill payment received
    (
        "cc_bill_payment",
        re.compile(
            r"(?i)(?:payment\s+of\s+<AMOUNT>.*(?:received|credited).*(?:credit\s+card|card)|"
            r"received\s+payment\s+of\s+<AMOUNT>.*card|"
            r"thank\s+you\s+for\s+(?:your\s+)?(?:credit\s+card\s+)?payment)"
        ),
    ),
    # 7. ATM cash withdrawal
    (
        "atm_cash",
        re.compile(
            r"(?i)\b(?:atm\s+(?:wdl|withdrawal|cash)|withdrawn\s+at\s+atm|cash\s+withdrawn)\b"
        ),
    ),
    # 8. UPI Debit / Credit
    (
        "upi_debit",
        re.compile(
            r"(?i)\bupi\b.*\b(?:debited|sent|paid|transferred|deducted|dr\b)"
            r"|\b(?:debited|sent|paid|transferred|deducted)\b.*\b(?:upi|vpa|@)\b"
        ),
    ),
    (
        "upi_credit",
        re.compile(
            r"(?i)\bupi\b.*\b(?:credited|received|cr\b)"
            r"|\b(?:credited|received)\b.*\b(?:upi|vpa|@)\b"
        ),
    ),
    # 9. Card spend
    (
        "card_spend",
        re.compile(
            r"(?i)(?:\b(?:credit|debit|forex|prepaid)\s+card\b|\bcard\s+(?:ending|xx|<IDENTIFIER>)|\bon\s+.*card\b)"
            r".*(?:\b(?:spent|debited|used|txn|transaction|purchase|charged|paid)\b|<AMOUNT>)"
            r"|(?:\b(?:spent|debited|used|txn|transaction|purchase|charged|paid)\b)"
            r".*(?:\b(?:credit|debit|forex|prepaid)\s+card\b|\bcard\s+(?:ending|xx|<IDENTIFIER>))"
        ),
    ),
    # 10. Bank account debit / credit (non-UPI)
    (
        "bank_account_debit",
        re.compile(
            rf"(?i){_CURRENCY_TOKEN_RE}.*\b(?:debited|withdrawn|deducted|paid|spent|sent|transferred|charged|dr\b)\b"
            rf"|\b(?:debited|withdrawn|deducted|spent|paid|charged)\b.*(?:{_CURRENCY_TOKEN_RE}|a/c|acct|account)"
        ),
    ),
    (
        "bank_account_credit",
        re.compile(
            rf"(?i){_CURRENCY_TOKEN_RE}.*\b(?:credited|deposited|received|salary|cr\b)\b"
            rf"|\b(?:credited|deposited|received)\b.*(?:{_CURRENCY_TOKEN_RE}|a/c|acct|account)"
        ),
    ),
    # 11. Balance / account summary
    (
        "balance_or_summary",
        re.compile(
            r"(?i)\b(?:avbl\s+bal|avail(?:able)?\s+bal(?:ance)?|clear\s+bal|closing\s+bal|"
            r"mini\s+statement|account\s+balance|bal\s+is\s+<AMOUNT>)\b"
        ),
    ),
    # 12. Loan / EMI / credit limit / insurance promos
    (
        "loan_emi_insurance_offer",
        re.compile(
            r"(?i)\b(?:pre-?approved|personal\s+loan|home\s+loan|credit\s+limit|"
            r"upgrade\s+your\s+card|convert\s+to\s+emi|no[\s-]*cost\s+emi|"
            r"insurance\s+policy|premium\s+due|loan\s+offer|instant\s+loan|apply\s+now)\b"
        ),
    ),
    # 13. Bank / card service & security notices
    (
        "bank_service_security_notice",
        re.compile(
            r"(?i)\b(?:hdfc|icici|sbi|axis|kotak|idfc|indusind|amex|citi|hsbc|yes\s+bank|rbl|"
            r"federal\s+bank|bank\s+a/c|credit\s+card|debit\s+card|netbanking|mobile\s+banking)\b"
            r".*\b(?:kyc|pin|dispatched|activated|blocked|logged\s+in|password|registered|"
            r"nominee|update|alert|service\s+request|complaint|limit|reward|statement|e-statement)\b"
        ),
    ),
    # 14. Cashback / reward / general promo
    (
        "cashback_reward_promo",
        re.compile(
            r"(?i)\b(?:cashback|reward\s+points?|voucher|coupon|promo\s+code|"
            r"flat\s+\d+%|upto\s+\d+%|up\s+to\s+\d+%|discount|off\s+on|win\s+|"
            r"free\s+gift|exclusive\s+offer|limited\s+period|shop\s+now|grab\s+now|avail\s+offer)\b"
        ),
    ),
]

# Non-financial / noise rules (checked after wallet tap fallback)
_NOISE_RULES: list[tuple[str, re.Pattern[str]]] = [
    # 15. Office commute / cab alerts
    (
        "office_commute_cab",
        re.compile(
            r"(?i)\b(?:moveinsync|cab\s+(?:arrived|assigned|details|trip|pickup)|"
            r"pickup\s+(?:at|time|scheduled)|drop\s+trip|office\s+shift|roster|escort)\b"
        ),
    ),
    # 16. Missed call / voicemail / telecom / recharge / data
    (
        "missed_call_voicemail",
        re.compile(
            r"(?i)\b(?:missed\s+call|tried\s+to\s+reach\s+you|you\s+have\s+.*calls?\s+from|"
            r"voice\s*mail|reachable\s+now)\b"
        ),
    ),
    (
        "telecom_recharge_data",
        re.compile(
            r"(?i)\b(?:data\s+(?:exhausted|consumed|alert|pack|quota)|daily\s+data|"
            r"50%\s+of|90%\s+of|100%\s+of|recharge|plan\s+(?:expir|validity)|caller\s+tune|"
            r"jio|airtel|vodafone|\bvi\b|bsnl|trai|dnd|5g\s+data|unlimited\s+calls)\b"
        ),
    ),
    # 17. Delivery / ecommerce / food
    (
        "delivery_ecommerce_order",
        re.compile(
            r"(?i)\b(?:out\s+for\s+delivery|delivered|dispatched|shipped|"
            r"order\s+(?:confirmed|placed|cancelled|id|#)|awb|tracking|courier|"
            r"amazon|flipkart|myntra|swiggy|zomato|blinkit|zepto|instamart|"
            r"bluedart|delhivery|ekart|dtdc|nykaa)\b"
        ),
    ),
    # 18. Travel / rides / bookings
    (
        "travel_booking_ticket",
        re.compile(
            r"(?i)\b(?:pnr|irctc|train\s+no|flight|boarding|check-?in|indigo|air\s+india|"
            r"vistara|makemytrip|goibibo|redbus|uber|ola|rapido|"
            r"booking\s+(?:confirmed|id)|ticket\s+booked|hotel)\b"
        ),
    ),
    # 19. Utility / govt / fastag / services
    (
        "govt_utility_service",
        re.compile(
            r"(?i)\b(?:aadhaar|uidai|digilocker|pan\s+card|passport|income\s+tax|itr\b|"
            r"epfo|pf\s+account|fastag|toll|electricity|bescom|msedcl|gas\s+bill|water\s+bill|"
            r"hospital|appointment|lab\s+report|vaccine|cowin|challan)\b"
        ),
    ),
    # 20. Generic marketing with link
    (
        "general_promo_link",
        re.compile(
            r"(?i)(?:<URL>|bit\.ly|tinyurl|amzn\.to).*\b(?:offer|sale|save|click|tap|explore|"
            r"check\s+out|download|register|subscribe|unsubscribe|opt\s*out|t&c|free|"
            r"know\s+more|book\s+now|join)\b"
            r"|\b(?:t&c\s+apply|unsubscribe|opt[\s-]*out|click\s+here|tap\s+here)\b"
        ),
    ),
]

RULES: list[tuple[str, re.Pattern[str]]] = [*_PRIMARY_RULES, *_NOISE_RULES]


def _extract_leading_app_and_body(text: str) -> tuple[str | None, str]:
    match = _LEADING_APP_HEADER_RE.match(text)
    if match is None:
        return None, text
    app_name = " ".join(match.group("app").strip().casefold().split())
    body = text[match.end() :].strip()
    return app_name, body


def categorize_template(
    template: str,
    *,
    source_channel: str = "sms",
    raw_text: str = "",
) -> tuple[str, str]:
    """Classify a normalized template (or alert text) into ``(category, macro_group)``."""
    raw_app, _ = _extract_leading_app_and_body(raw_text) if raw_text else (None, "")
    tmpl_app, body_template = _extract_leading_app_and_body(template)
    app_name = raw_app or tmpl_app

    # For notifications, match against the header-stripped body so `[App Name]` does not
    # distort regexes (e.g., `[Google Pay]` or `[Bank Name]`).
    candidate_text = body_template if (source_channel != "sms" or tmpl_app is not None) else template

    for name, pattern in _PRIMARY_RULES:
        if pattern.search(candidate_text):
            return name, CATEGORY_SPECS[name]["macro_group"]

    # Verb-free wallet tap banners (e.g., `[Google Wallet]\nStarbucks\n$5.75 · Visa ••1234`)
    if app_name in _WALLET_TAP_APPS:
        check_text = raw_text or template
        if not _WALLET_NON_DEBIT_CUE.search(check_text) and _WALLET_AMOUNT_CUE.search(
            body_template or check_text
        ):
            return "card_spend", CATEGORY_SPECS["card_spend"]["macro_group"]

    for name, pattern in _NOISE_RULES:
        if pattern.search(candidate_text):
            return name, CATEGORY_SPECS[name]["macro_group"]

    return "uncategorized_or_personal", CATEGORY_SPECS["uncategorized_or_personal"]["macro_group"]

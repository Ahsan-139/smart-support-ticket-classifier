"""
Generate data/support_tickets.csv for the Smart Support Ticket Classifier project.

Why this script exists
----------------------
We could not find a public dataset that uses exactly our four categories
(Account Access, Billing Issue, Technical Issue, General Inquiry), so we built one.

How the data is built
---------------------
1. Hand-written "core" customer messages (55 per category). Some are deliberately
   ambiguous (e.g. "I cannot log in to see my invoice") so the model has to work for it.
2. Each core message is expanded into several realistic variants by changing the
   opening, the closing, synonyms (cannot / unable to, charged / billed, ...),
   capitalisation, punctuation and by adding the occasional typo.
3. Real-world data-quality problems are injected on purpose (duplicates, missing values,
   inconsistent category labels, stray whitespace, junk messages) so that the cleaning
   step in the notebook has real work to do.

Run:  python scripts/generate_dataset.py
Output: data/support_tickets.csv   (fixed random seed => reproducible)

Columns: ticket_id, message, category, source_msg_id
  source_msg_id = id of the hand-written message a row was derived from. It is NOT used as a
  model feature. The notebook uses it only to run a stricter evaluation in which the model is
  tested on hand-written messages it has never seen in any form.
"""
import random
import re
from pathlib import Path

import pandas as pd

SEED = 42
rng = random.Random(SEED)

# --------------------------------------------------------------------------- #
# 1. Core messages
# --------------------------------------------------------------------------- #
CORES = {
    "Account Access": [
        "i forgot my password and cannot log in",
        "i cannot access my account even after resetting my password",
        "the verification code is not working",
        "i never received the verification code on my phone",
        "my account has been locked after too many login attempts",
        "the password reset email never arrives in my inbox",
        "i want to recover my account because i no longer have access to my old email",
        "two factor authentication keeps rejecting my code",
        "it says my username or password is incorrect but i am sure they are right",
        "i changed my phone number and now i cannot get the login code",
        "i am unable to sign in with my google account",
        "my account was suspended and i cannot sign in",
        "the reset password link has expired",
        "i think someone else hacked my account and changed my password",
        "i cannot verify my email address to finish signing in",
        "the login page keeps sending me back to the sign in screen",
        "how do i unlock my account",
        "i lost my authenticator app and cannot log in",
        "my security question answer is not being accepted",
        "i am locked out of my profile",
        "i cannot change my password because the old password is rejected",
        "the otp code expires before i can type it",
        "i want to regain access to my deactivated account",
        "my account says it is disabled for security reasons",
        "i do not remember the email i used to register",
        "sign in with facebook is not letting me into my account",
        "i keep getting an invalid credentials message",
        "i need to update my recovery email because i lost access to the old one",
        "the sms code for logging in never comes",
        "i cannot reset my pin to get into my account",
        "please help me recover my login details",
        "my login credentials are rejected on the mobile app but work elsewhere",
        "account verification failed and i cannot continue to log in",
        "i am getting a message that my session expired and i cannot log back in",
        "i cannot get past the captcha when trying to log in",
        "someone tried to log in to my account and now it is locked",
        "my username is not recognized by the system",
        "i need to reset my password but i no longer have the registered phone number",
        "i enabled two step verification and now i cannot get in",
        "my account got logged out and now it asks for a verification code that i do not have",
        "how can i recover my account if i forgot my username",
        "the magic login link i received does not work",
        "i cannot authenticate with my fingerprint anymore and password login also fails",
        "my account access was revoked without any notice",
        "i am not able to log into my dashboard after changing my password",
        # ambiguous / mixed-signal (primary intent = getting into the account)
        "i cannot log in to see my invoice",
        "i am locked out of my account and cannot check my payment history",
        "i cannot sign in to cancel my subscription",
        "the app logs me out and says my password is wrong",
        "i cannot log in to download my receipt",
        "my account is blocked so i cannot submit the form",
        "i need to recover my account to access my billing details",
        "after the update i cannot sign in and it says invalid credentials",
        "i cannot open my profile because the verification step fails",
        "i am unable to log in on my new phone",
    ],
    "Billing Issue": [
        "i was charged twice for my monthly subscription",
        "my payment was deducted twice",
        "i want a refund for my last payment",
        "my subscription renewal was charged incorrectly",
        "i have not received my invoice for this month",
        "the amount on my invoice is different from what i agreed to pay",
        "i cancelled my subscription but you still charged my card",
        "please refund the charge from yesterday",
        "my credit card was declined even though it has enough balance",
        "i want to update my payment method on file",
        "i was billed for a plan i never subscribed to",
        "there is an unknown charge on my bank statement from your company",
        "my refund has not arrived yet after two weeks",
        "the discount code was not applied to my total",
        "i was overcharged on my last bill",
        "can you send me a receipt for my payment",
        "my payment went through but my order shows as unpaid",
        "i need a tax invoice for my company",
        "you charged me after my free trial ended without any warning",
        "my annual subscription was renewed without my permission",
        "the payment failed but the money was deducted from my account",
        "i would like to dispute a charge on my statement",
        "why was i charged a late fee",
        "my bill shows a charge for a service i did not use",
        "i paid with paypal and the transaction is still pending",
        "i need to change the billing address on my invoice",
        "refund request for a duplicate transaction",
        "the price i was charged is higher than the price on your website",
        "my subscription fee increased and i was not informed",
        "i want to cancel my subscription and get my money back",
        "the coupon i used did not reduce my bill",
        "my card has been charged but i did not receive a confirmation of payment",
        "i see two identical transactions for the same order",
        "my monthly payment keeps getting declined by your system",
        "please explain the extra fee on my latest invoice",
        "i was charged in the wrong currency",
        "the refund was only partial and i need the remaining amount",
        "i need a copy of my last three invoices",
        "i was charged for an upgrade i did not request",
        "my payment receipt shows the wrong name",
        "the installment payment was deducted but not recorded",
        "the bank deducted the money but my subscription is still not active",
        "the proration on my plan change looks wrong on the bill",
        "my debit card was charged after i removed it from my account",
        "can i get a refund because i accidentally bought the premium plan",
        # ambiguous / mixed-signal (primary intent = money)
        "i was charged for an account i closed last month",
        "i upgraded my account but the payment did not go through",
        "my card was charged and now my account shows the free plan",
        "the invoice page shows a different amount than my card statement",
        "i was charged for an extra user i never added",
        "payment was taken but the app still says my trial expired",
        "i paid for the premium plan but my features are still locked",
        "the checkout charged me and then gave an error",
        "i was billed after i deleted my account",
        "i want my money back because the app kept failing",
    ],
    "Technical Issue": [
        "the application keeps crashing",
        "the website is not loading properly",
        "i receive an error every time i submit a form",
        "the app freezes when i open the settings page",
        "pages are loading very slowly today",
        "i see a 500 internal server error",
        "the upload button does not work",
        "the app crashes as soon as i open it",
        "my files fail to sync between devices",
        "the notification feature stopped working",
        "the search bar returns no results even though the data exists",
        "the video keeps buffering and stops playing",
        "there is a bug in the export to pdf feature",
        "the mobile app shows a blank white screen",
        "i get a timeout error when i try to save my work",
        "the dashboard charts are not displaying correctly",
        "the website layout is broken on my phone",
        "the app is draining my battery and running slowly",
        "clicking the submit button does nothing",
        "the page shows error 404 when i click on reports",
        "the download gets stuck at 99 percent",
        "the software throws an exception after the latest update",
        "images are not loading on the website",
        "the app will not install on my android phone",
        "the chat feature is lagging and messages are delayed",
        "my data is not showing up after the update",
        "the system is very slow when i apply filters",
        "there is a glitch where the buttons overlap on the screen",
        "the application closes by itself after a few seconds",
        "i cannot attach files because the uploader keeps failing",
        "the checkout page crashes before i can finish",
        "the api returns an error when i send a request",
        "my dark mode setting resets every time i restart the app",
        "the app is not compatible with my new operating system version",
        "the page keeps refreshing and i lose everything i typed",
        "the printing function is not working from the web portal",
        "the error message says something went wrong please try again",
        "the audio is out of sync in the video calls",
        "the integration with my calendar stopped working",
        "the report generation never finishes",
        "the website works on chrome but crashes on firefox",
        "the app shows a loading spinner forever",
        "the dropdown menu does not open",
        "i found a bug that deletes my draft when i switch tabs",
        "the system went down and i cannot use any features",
        # ambiguous / mixed-signal (primary intent = something is broken)
        "the login page crashes when i click sign in",
        "the payment page shows an error when i enter my card details",
        "the invoice pdf will not download",
        "the password reset page shows a server error",
        "the verification code page keeps loading forever",
        "the subscription page is not loading",
        "the website crashes when i open my account settings",
        "the app freezes on the billing screen",
        "the sign in button is not responding on mobile",
        "an error appears every time i try to open my profile",
    ],
    "General Inquiry": [
        "what services do you offer",
        "how can i upgrade my plan",
        "what are your operating hours",
        "do you offer a student discount",
        "where can i find your privacy policy",
        "is there a mobile app available for your service",
        "what is the difference between the basic and premium plans",
        "how do i contact your sales team",
        "do you have an office in my city",
        "can i use your service in other countries",
        "what payment methods do you accept",
        "how long does shipping usually take",
        "is there a free trial available",
        "what features are included in the pro plan",
        "do you provide training for new users",
        "how do i add another team member to my plan",
        "can you tell me more about your enterprise options",
        "what is your return policy",
        "when will the new feature be released",
        "do you have a user guide or documentation",
        "are you open on public holidays",
        "how do i become a partner or reseller",
        "which browsers do you support",
        "do you offer discounts for annual plans",
        "how do i change my profile picture",
        "can i transfer my subscription to someone else",
        "what languages does your platform support",
        "how many users can i add to the standard plan",
        "is my data stored securely and where",
        "do you have an affiliate program",
        "what is the process to become a verified seller",
        "can i schedule a demo of your product",
        "how do i update my notification preferences",
        "do you offer customer support on weekends",
        "where can i find the terms and conditions",
        "what happens to my data if i cancel my plan",
        "how do i get a certificate after completing a course",
        "does the premium plan include priority support",
        "can i integrate your product with other tools",
        "what is the maximum file size i can upload",
        "how do i join your community forum",
        "is there a limit on the number of projects i can create",
        "do you plan to add a dark mode",
        "i would like to know more about your pricing tiers",
        "how does your referral program work",
        # ambiguous / mixed-signal (looks like another class but is only a question)
        "how do i reset my password",
        "how can i check my billing history",
        "how do i cancel my subscription",
        "can you explain how your pricing works",
        "where can i download my invoices",
        "is it possible to use the app offline",
        "how long does it take to process a refund",
        "how often do you release updates",
        "do you charge for extra storage",
        "what should i do if i want to change my username",
    ],
}

# How many variants to create from each core message (General Inquiry is smaller on purpose
# so the dataset shows a mild, realistic class imbalance).
VARIANTS_PER_CORE = {
    "Account Access": 7,
    "Billing Issue": 7,
    "Technical Issue": 7,
    "General Inquiry": 5,
}

# --------------------------------------------------------------------------- #
# 2. Variation helpers
# --------------------------------------------------------------------------- #
OPENERS = (
    [""] * 7
    + ["hi,", "hello,", "hello team,", "good morning,", "hey,", "hi support,",
       "dear support team,", "hi there,", "to whom it may concern,",
       "i have a problem.", "need help:", "urgent:", "hi, i hope you are well."]
)
CLOSERS = [
    ("", ""), ("", ""), ("", ""),
    ("please help", "."), ("thanks", "."), ("thank you in advance", "."),
    ("please advise", "."), ("can someone look into this", "?"),
    ("i have been waiting for a while", "."), ("i need an answer asap", "."),
    ("waiting for your reply", "."), ("let me know what to do next", "."),
]
SYNONYMS = [
    (r"\bcannot\b", ["cannot", "can not", "can't", "am unable to"]),
    (r"\bthe app\b", ["the app", "the application", "the mobile app"]),
    (r"\bcharged\b", ["charged", "billed"]),
    (r"\bthe website\b", ["the website", "the site", "the web page"]),
    (r"\blog in\b", ["log in", "sign in"]),
    (r"\blogin\b", ["login", "sign in"]),
    (r"\bi want\b", ["i want", "i would like", "i need"]),
    (r"\bmy payment\b", ["my payment", "my transaction"]),
]
QUESTION_STARTS = ("how", "what", "where", "when", "which", "why", "do ", "does ", "is ", "are ", "can ")


def apply_synonyms(text):
    for pattern, options in SYNONYMS:
        if re.search(pattern, text) and rng.random() < 0.5:
            choice = rng.choice(options)
            text = re.sub(pattern, choice, text, count=1)
    return text


def add_typo(text):
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    pos = rng.randint(1, len(w) - 3)
    if rng.random() < 0.5:                       # swap two neighbouring letters
        w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    else:                                        # drop a letter
        w = w[:pos] + w[pos + 1:]
    words[i] = w
    return " ".join(words)


def capitalise_sentences(text):
    text = re.sub(r"\bi\b", "I", text)
    return re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def normalise(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def make_variant(core):
    text = apply_synonyms(core)
    if rng.random() < 0.15:
        text = add_typo(text)
    is_question = text.startswith(QUESTION_STARTS) and not text.startswith("can i get")
    opener = rng.choice(OPENERS)
    closer, closer_punct = rng.choice(CLOSERS)

    style = rng.random()
    if style < 0.55:                              # normal sentence case
        body = text + ("?" if is_question else ".")
        msg = " ".join(p for p in [opener, body, (closer + closer_punct) if closer else ""] if p)
        return capitalise_sentences(msg)
    if style < 0.85:                              # lazy typing: lowercase, no final punctuation
        msg = " ".join(p for p in [opener, text, closer] if p)
        return msg
    if style < 0.95:                              # excited
        msg = " ".join(p for p in [opener, text, closer] if p)
        return msg + "!"
    msg = " ".join(p for p in [opener, text, closer] if p)   # shouting
    return msg.upper()


# --------------------------------------------------------------------------- #
# 3. Build the clean dataset
# --------------------------------------------------------------------------- #
rows, seen = [], set()
source_counter = 0
for category, cores in CORES.items():
    for core in cores:
        source_counter += 1
        source_id = f"M{source_counter:03d}"
        made, attempts = 0, 0
        while made < VARIANTS_PER_CORE[category] and attempts < 200:
            attempts += 1
            msg = make_variant(core)
            key = normalise(msg)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"message": msg, "category": category, "source_msg_id": source_id})
            made += 1

df = pd.DataFrame(rows)

# --------------------------------------------------------------------------- #
# 4. Inject realistic data-quality problems
# --------------------------------------------------------------------------- #
# 4a. inconsistent category labels (~5 % of rows)
LABEL_NOISE = {
    "Account Access": ["account access", "ACCOUNT ACCESS", " Account Access ", "Account access", "Account Acess"],
    "Billing Issue": ["billing issue", "BILLING ISSUE", "Billing Issue ", "Billing", "billing"],
    "Technical Issue": ["technical issue", "Technical issue", "TECHNICAL ISSUE", "Tech Issue", "Technical"],
    "General Inquiry": ["general inquiry", "General Inquiry ", "General enquiry", "GENERAL INQUIRY"],
}
for idx in rng.sample(range(len(df)), k=int(0.05 * len(df))):
    df.at[idx, "category"] = rng.choice(LABEL_NOISE[df.at[idx, "category"]])

# 4b. stray whitespace in messages (~3 %)
for idx in rng.sample(range(len(df)), k=int(0.03 * len(df))):
    df.at[idx, "message"] = "  " + df.at[idx, "message"].replace(" ", "  ", 1) + " "

# 4c. missing values
for idx in rng.sample(range(len(df)), k=12):
    df.at[idx, "message"] = None
for idx in rng.sample(range(len(df)), k=8):
    df.at[idx, "category"] = None

# 4d. junk messages with arbitrary labels
junk = ["???", "asdf", "test", "hello", ".", "n/a"]
cats = list(CORES)
junk_rows = pd.DataFrame({"message": junk, "category": [rng.choice(cats) for _ in junk],
                          "source_msg_id": [f"JUNK{i}" for i in range(1, len(junk) + 1)]})
df = pd.concat([df, junk_rows], ignore_index=True)

# 4e. exact duplicate rows (~2 %)
dupes = df.sample(n=int(0.02 * len(df)), random_state=SEED)
df = pd.concat([df, dupes], ignore_index=True)

# --------------------------------------------------------------------------- #
# 5. Shuffle, add ids, save
# --------------------------------------------------------------------------- #
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "ticket_id", [f"T{i:04d}" for i in range(1, len(df) + 1)])

out = Path(__file__).resolve().parent.parent / "data" / "support_tickets.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")

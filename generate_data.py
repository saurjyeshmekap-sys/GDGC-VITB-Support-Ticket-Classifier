"""Reproducible synthetic dataset of VIT Bhopal student support tickets (seed=42).

Realism controls: shared openers/closers (carry no class signal), varied lengths,
shorthand and informal wording, hostel block names/aliases matching the real campus layout,
~12% cross-department borderline rows per class
(N_BORDER ambiguous templates + N_HYBRID mixed-intent tickets).
"""
import random
import re
from pathlib import Path

import pandas as pd

SEED = 42
PER_CLASS = 150
N_BORDER = 4     # borderline templates per class (all 4 used once or more)
N_HYBRID = 17    # mixed-intent tickets per class -> (4+17)/150 = 14% cross-department overlap
OUT = Path(__file__).resolve().parent / "data" / "tickets.csv"
CATEGORIES = ["academics", "hostel", "technical support", "administration"]

SUBJECTS = ["DSA", "OS", "Java", "DBMS", "discrete maths", "DLCA", "physics", "python", "COA", "probability"]

# Real VIT Bhopal hostel blocks: 2 girls blocks, Special Block (girls), MPH (girls), 8 boys blocks.
BLOCKS = (
    [f"Girls Hostel Block {n}" for n in (1, 2)]
    + ["Special Block", "MPH"]
    + [f"Boys Hostel Block {n}" for n in range(1, 9)]
)
# Students often shorten block names, so ~35% of tickets use an alias.
BLOCK_ALIASES = {
    "Special Block": ["special block", "special block girls hostel"],
    "MPH": ["MPH", "MPH girls hostel"],
    **{f"Girls Hostel Block {n}": [f"girls block {n}", f"GH{n}", f"GH-{n}"] for n in (1, 2)},
    **{f"Boys Hostel Block {n}": [f"boys block {n}", f"BH{n}", f"BH-{n}"] for n in range(1, 9)},
}

LABS = ["AB1 lab", "AB2 lab 204", "CSE lab", "library lab", "ECE lab"]
ROOMS = ["AB1-301", "AB2 classroom 105", "the seminar hall", "the auditorium", "AB3-212"]
DAYS = ["two", "three", "four", "five", "six", "ten"]
YEARS = ["first", "second", "third"]

CORE = {
    "academics": [
        "the {sub} CAT 1 question paper had topics that were never taught in class",
        "when will the re-evaluation result of {sub} be published, it was due last week",
        "can i take {sub} as a pathway elective in place of the basket course",
        "faculty is not giving the marks breakup of my {sub} assignment",
        "is the grade improvement exam available for {sub}, i want to raise my CGPA",
        "nobody has told us the {sub} lab viva schedule yet",
        "i want to apply for re-evaluation of my {sub} FAT paper",
        "{sub} CAT 2 marks are still not updated, faculty says marks were already submitted",
        "FFCS slots of {sub} and {sub2} are clashing, cannot finish my registration",
        "attendance for {sub} shows {pct} percent but i attended almost every class",
        "missed the {sub} FAT because of illness, is there any make up exam",
        "faculty of {sub} has not covered units 4 and 5 and the exam is in two weeks",
        "want to change my elective from {sub} to {sub2} before the add drop window closes",
        "my {sub} grade looks wrong, my internal and FAT total should give a higher grade",
        "timetable for {sub} lab keeps changing without any notice",
        "when does the course withdrawal window open this semester",
        "lab internal marks of {sub} are missing from my record",
        "our {sub} syllabus and previous year question papers are not shared by the department",
        "capstone project review panel has not been allotted yet to our team",
        "need guidance on how credits for the minor program are counted",
        "the {sub} faculty keeps cancelling classes and we are behind the syllabus",
    ],
    "hostel": [
        "the geyser in the {block} washroom gives electric shocks",
        "i lost my room key and the caretaker is asking for a deposit",
        "need permission for my parents to stay in the {block} guest room this weekend",
        "induction and iron box were taken during room inspection, what is the rule",
        "bed bugs in my room mattress, need pest control",
        "mess breakfast on sunday closes before 8 so most of us miss it",
        "no hot water in {block} bathrooms for {days} mornings",
        "mess food quality is really bad, found a hair in the dal yesterday",
        "warden is not responding to my room change request",
        "the fan in my room makes a loud noise and the tube light is fused",
        "washroom on floor {floor} of {block} has not been cleaned for {days} days",
        "water cooler near the {block} lift is not working",
        "need late entry permission, gate closes before i reach hostel",
        "my bed mattress is torn and needs to be replaced",
        "mess menu is the same every day, no variety at all",
        "laundry guy lost two of my shirts again",
        "roommate is very noisy at night, i want to shift to another room",
        "power cut in {block} every night and the inverter is not working",
        "saw cockroaches near the mess kitchen",
        "weekend outpass is still pending with the warden",
        "drinking water in {block} tastes weird and smells",
    ],
    "technical support": [
        "my vit mail says storage full and i cannot receive any new mails",
        "VTOP shows a blank page after login on my mobile browser",
        "zoom license is not working on the classroom pc in {room}",
        "github student pack verification keeps failing with my college mail",
        "the internet speed in {room} is so slow that video lectures keep buffering",
        "biometric machine in {lab} is not detecting my fingerprint",
        "cannot login to VTOP, captcha keeps failing again and again",
        "Wi-Fi keeps disconnecting in {room} during lectures",
        "LMS is not opening, it just shows a 502 error",
        "password reset link for my vit mail is not coming",
        "pc in {lab} is not booting, screen stays black",
        "projector in {room} is not connecting through HDMI",
        "VPN for library e-resources fails to connect from my laptop",
        "OTP not received on my registered number for VTOP login",
        "MATLAB license is not activating on my laptop",
        "printer in the library is jammed and not responding",
        "campus Wi-Fi asks me to login every few minutes on my phone",
        "exam portal page crashes whenever i click submit",
        "need access to cloud lab credits, my account says permission denied",
        "ms teams is not linked to my college email id",
        "software installation in {lab} is blocked, need admin access for python",
    ],
    "administration": [
        "need a character certificate for my passport application",
        "when does convocation registration open and what are the charges",
        "i paid the semester fee twice by mistake, how do i get the extra amount refunded",
        "need a medium of instruction certificate for admission abroad",
        "the office has not issued my last semester mark sheet yet",
        "request to update my phone number and email in the university records",
        "need a bonafide certificate for my education loan",
        "fee receipt of last semester is not available, need a copy",
        "lost my ID card, what is the procedure for a duplicate",
        "scholarship amount is still not credited to my account",
        "need a no dues certificate for my internship joining",
        "how do i apply for official transcripts for my masters application",
        "my date of birth is wrong in university records, how to correct it",
        "want to apply for a campus bus pass for this semester",
        "when will my caution deposit refund be processed",
        "need NOC from the university to do internship at an outside company",
        "what is the process for migration certificate",
        "request for late fee waiver as my bank transfer got delayed",
        "railway concession form needs a signature from the office",
        "where do i collect my provisional degree documents",
        "parent income certificate submission for fee concession, which office",
    ],
}

# Label is the department that really owns the issue, but wording borrows cues from another one.
BORDER = {
    "academics": [
        "VTOP is not showing my {sub} grade even after the re-evaluation result was announced",
        "LMS shows wrong marks for my {sub} assignment and the faculty has not corrected it",
        "need bonafide for attendance condonation, which faculty approves it",
        "my {sub} hall ticket is not generated, faculty says registration is incomplete",
    ],
    "hostel": [
        "Wi-Fi in {block} room has no signal for {days} days, warden says to complain",
        "hostel fee receipt does not match my room allotment in {block}",
        "mess bill is wrong on the fee portal, the mess manager says it is fine",
        "ID card not scanning at the hostel gate so security is not letting me in",
    ],
    "technical support": [
        "VTOP fee payment page threw an error and money was deducted",
        "Wi-Fi router in my hostel block is dead, so i cannot attend the online lab",
        "LMS is not showing assignment deadline for {sub}, probably some bug",
        "ID card barcode is not working on the library kiosk system",
    ],
    "administration": [
        "fee portal on VTOP is down so i cannot download the fee receipt for bonafide",
        "ID card not scanning at the hostel gate, need replacement from the office",
        "need bonafide for the re-evaluation form submission, office says come after FAT",
        "hostel fee refund not processed, accounts says warden has to approve",
    ],
}

OPENERS = ["", "", "", "hi sir", "hello", "good morning", "respected sir/madam", "urgent",
           "need help", "i am a {year} year student", "regarding an issue", "dear team"]
CLOSERS = ["", "", "", "please look into this", "pls help asap", "this is going on for {days} days",
           "kindly resolve soon", "thanks", "it is affecting my studies", "reg no is in the mail"]
CONNECT = [" also ", " and also ", ", btw ", " plus "]
TYPO_SWAPS = False   # True = random letter swaps (creates real misspellings like "hosetl"); realism now comes from
                     # shorthand (pls, bcoz, u, n, msg), mixed casing, openers/closers and mixed-intent tickets
SHORT = {"please": ["pls", "plz"], "because": ["bcoz", "bcz"], "you": ["u"], "and": ["n"],
         "message": ["msg"], "tomorrow": ["tmrw"], "registration": ["regn"]}


def pick_block(rng):
    block = rng.choice(BLOCKS)
    if rng.random() < 0.35:
        block = rng.choice(BLOCK_ALIASES[block])
    return block


def slots(rng):
    sub, sub2 = rng.sample(SUBJECTS, 2)
    return dict(sub=sub, sub2=sub2, block=pick_block(rng), floor=rng.randint(1, 6),
                lab=rng.choice(LABS), room=rng.choice(ROOMS), days=rng.choice(DAYS),
                pct=rng.randint(62, 74), year=rng.choice(YEARS))


def noisify(text, rng):
    words = text.split()
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in SHORT and rng.random() < 0.5:
            words[i] = rng.choice(SHORT[lw])
        elif len(w) > 5 and w.isalpha() and rng.random() < 0.05:
            j = rng.randrange(1, len(w) - 2)   # random draws kept so the dataset stays identical
            if TYPO_SWAPS:
                words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def compose(template, rng):
    s = slots(rng)
    opener = rng.choice(OPENERS).format(**s)
    closer = rng.choice(CLOSERS).format(**s)
    body = noisify(template.format(**s), rng)
    text = " ".join(p for p in [opener + "," if opener else "", body, closer] if p)
    r = rng.random()
    if r < 0.30:
        text = text.lower()
    elif r < 0.40:
        text = text[0].upper() + text[1:]
    return text + rng.choice(["", "", ".", "!"])


def core_t(label, rng):
    return rng.choice(CORE[label])


def border_t(label, rng):
    return rng.choice(BORDER[label])


def hybrid_t(label, rng):
    other = rng.choice([c for c in CATEGORIES if c != label])
    return rng.choice(CORE[label]) + rng.choice(CONNECT) + rng.choice(CORE[other]).lower()


def build_class(label, rng, seen):
    rows = []
    plan = ((border_t, N_BORDER), (hybrid_t, N_HYBRID), (core_t, PER_CLASS - N_BORDER - N_HYBRID))
    for maker, count in plan:
        made, attempts = 0, 0
        while made < count:
            attempts += 1
            if attempts > 20000:
                raise RuntimeError(f"Could not generate enough unique rows for {label}")
            text = compose(maker(label, rng), rng)
            key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"text": text, "category": label})
            made += 1
    return rows


def main():
    rng = random.Random(SEED)
    seen, rows = set(), []
    for label in CATEGORIES:
        rows.extend(build_class(label, rng, seen))
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    df.insert(0, "ticket_id", [f"T{i + 1:04d}" for i in range(len(df))])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} tickets to {OUT}")
    print(df["category"].value_counts().to_string())
    print("\nSample rows:")
    print(df.sample(6, random_state=SEED)[["category", "text"]].to_string(index=False))


if __name__ == "__main__":
    main()

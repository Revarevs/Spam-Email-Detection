"""Spam email detector. Run with python -m streamlit run app.py (Python 3.12).
Community Cloud provides Streamlit. All other imports use standard Python.
"""
import random
import html
import io
import tarfile
from pathlib import Path
from urllib.request import urlopen
from email import policy
from email.parser import BytesParser
from collections import Counter
from math import log
import re

import streamlit as st


def words(text):
    return re.findall(r"\b[a-z]+\b", text.lower())


def train(rows):
    documents = Counter(label for _, label in rows)
    counts = {"ham": Counter(), "spam": Counter()}
    for text, label in rows:
        counts[label].update(words(text))

    vocabulary = set(counts["ham"]) | set(counts["spam"])
    if not vocabulary or set(documents) != {"ham", "spam"}:
        raise ValueError("Training needs words and examples of both labels.")

    prior, weights = {}, {}
    for label in counts:
        prior[label] = log(documents[label] / len(rows))
        total = sum(counts[label].values()) + len(vocabulary)
        weights[label] = {
            word: log((counts[label][word] + 1) / total)
            for word in vocabulary
        }
    return prior, weights

def predict(model, text):
    prior, weights = model
    tokens = words(text)
    scores = {}
    for label in prior:
        # A word missing from the whole training set adds no evidence.
        scores[label] = prior[label] + sum(weights[label].get(w, 0) for w in tokens)
    return max(scores, key=scores.get)


def read_email(raw):
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    subject = str(msg.get("subject", ""))
    part = msg.get_body(preferencelist=("plain", "html"))
    body = ""
    if part is not None:
        data = part.get_payload(decode=True) or b""
        try:
            body = data.decode(part.get_content_charset() or "utf-8", errors="replace")
        except (LookupError, UnicodeError):
            body = data.decode("utf-8", errors="replace")
        if part.get_content_type() == "text/html":
            body = html.unescape(re.sub(r"<[^>]*>", " ", body))
    return " ".join((subject + " " + body).split())

def load_archive(group, label):
    name = f"20030228_{group}.tar.bz2"
    path = Path(__file__).with_name(name)
    if path.exists():
        data = path.read_bytes()
    else:
        url = "https://spamassassin.apache.org/old/publiccorpus/" + name
        with urlopen(url, timeout=18) as response:
            data = response.read()
    rows, skipped = [], 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
        for member in archive:
            if not member.isfile() or not re.match(r"^\d+\.", Path(member.name).name):
                continue
            raw = archive.extractfile(member).read()
            try:
                text = read_email(raw)
            except (ValueError, LookupError, TypeError, IndexError, AttributeError):
                skipped += 1
                continue
            if words(text):
                rows.append((text, label))
            else:
                skipped += 1
    print(group, "loaded", len(rows), "| skipped", skipped)
    if not rows:
        raise ValueError("Check the archive and filenames before continuing.")
    return rows


practice = [
    ("Please confirm your interview slot for tomorrow", "ham"),
    ("Are you free for the project meeting", "ham"),
    ("Your mock interview starts at ten", "ham"),
    ("The placement office shared the interview schedule", "ham"),
    ("We can review the project report after class", "ham"),
    ("Please bring your resume to the placement meeting", "ham"),
    ("The team meeting is tomorrow morning", "ham"),
    ("Can we move the mock interview to Friday", "ham"),
    ("Claim a free prize now", "spam"),
    ("Congratulations you won a cash prize", "spam"),
    ("Get your free reward today", "spam"),
    ("Claim cash now limited time offer", "spam"),
    ("Congratulations collect your prize today", "spam"),
    ("Win cash and claim a bonus reward", "spam"),
    ("Exclusive offer get free cash now", "spam"),
    ("Your reward is waiting claim it today", "spam"),
]


@st.cache_resource(show_spinner="Preparing the classifier from public email samples…")
def public_model():
    """Cache model parameters and aggregate metrics only. Never cache user input."""
    raw_rows = []
    for group, label in [("easy_ham", "ham"), ("hard_ham", "ham"), ("spam", "spam")]:
        raw_rows.extend(load_archive(group, label))

    # Remove repeated word sequences and discard conflicting labels.
    unique, conflicts = {}, set()
    for text, label in raw_rows:
        key = " ".join(words(text))
        if key in unique and unique[key][1] != label:
            conflicts.add(key)
        unique[key] = (text, label)
    emails = [row for key, row in unique.items() if key not in conflicts]
    rng = random.Random(42)
    training, test = [], []
    for label in ["ham", "spam"]:
        group = [row for row in emails if row[1] == label]
        rng.shuffle(group)
        cut = int(0.8 * len(group))
        training.extend(group[:cut])
        test.extend(group[cut:])
    if any(sum(y == label for _, y in training) < 2 for label in ("ham", "spam")):
        raise ValueError("Insufficient examples")
    model = train(training)
    counts = Counter((y, predict(model, x)) for x, y in test)
    tp = counts["spam", "spam"]
    fp = counts["ham", "spam"]
    fn = counts["spam", "ham"]
    summary = {
        "training": len(training), "test": len(test), "fp": fp, "fn": fn,
        "precision": f"{tp/(tp+fp):.1%}" if tp+fp else "N/A",
        "recall": f"{tp/(tp+fn):.1%}" if tp+fn else "N/A",
    }
    return model, summary


def explain(model, text):
    """Rank each word by its contribution to the difference in log scores."""
    _, weights = model
    tokens = words(text)
    known = Counter(w for w in tokens if w in weights["ham"])
    if not known:
        return None
    effects = {w: n * (weights["spam"][w] - weights["ham"][w]) for w, n in known.items()}
    ranked = sorted(effects, key=lambda w: abs(effects[w]), reverse=True)
    return {
        "label": predict(model, text),
        "recognized": sum(known.values()), "total": len(tokens),
        "spam": [w for w in ranked if effects[w] > 0][:5],
        "ham": [w for w in ranked if effects[w] < 0][:5],
    }


def fill(subject, body):
    st.session_state["subject"] = subject
    st.session_state["body"] = body


def main():
    st.set_page_config(page_title="Spam or inbox?", page_icon="✉️", layout="centered")
    st.caption("EMAIL CLASSIFICATION   /   MULTINOMIAL NAIVE BAYES")
    st.title("Spam or inbox?")
    st.write("Try two emails that both say **free**. See which other words change the prediction.")
    st.caption("Use fictional English messages. The server processes your text. Never paste private email or passwords.")

    try:
        model, stats = public_model()
    except Exception as error:
        # Keep the teaching examples available if the external archives are down.
        print("Public model unavailable:", type(error).__name__)
        model, stats = train(practice), None
        st.warning("Practice mode · Public data unavailable. Predictions use only 16 invented messages. "
                   "Reload to retry. Use these results for illustration only.")

    if stats:
        st.caption(f"Apache SpamAssassin · {stats['training']:,} training emails · 2003 archives")
    left, middle, right = st.columns([2, 2, 1])
    left.button("Interview invitation", on_click=fill,
                args=("Mock interview", "Are you free for a meeting tomorrow morning?"), width="stretch")
    middle.button("Prize offer", on_click=fill,
                  args=("Congratulations", "Claim your free cash prize and bonus reward now!"), width="stretch")
    right.button("Clear", on_click=fill, args=("", ""), width="stretch")

    with st.container(border=True):
        subject = st.text_input("Subject", key="subject", max_chars=200, placeholder="Optional")
        body = st.text_area("Message", key="body", height=140, max_chars=6000,
                            placeholder="Type a sample email or choose an example above.")
        check = st.button("Check email", type="primary", width="stretch")

    if check:
        message = (subject + " " + body).strip()
        result = explain(model, message)
        if not message:
            st.info("Enter a subject or message first.")
        elif result is None:
            st.info("No familiar English words found. Try a longer sample.")
        else:
            if result["label"] == "spam":
                st.warning("Prediction · Likely spam")
            else:
                st.success("Prediction · Likely legitimate")
            st.caption(f"Recognized {result['recognized']} of {result['total']} word occurrences. "
                       "A prediction cannot verify the sender or the safety of a link.")
            a, b = st.columns(2)
            for col, label, key in [(a, "Words favoring spam", "spam"), (b, "Words favoring the inbox", "ham")]:
                col.markdown(f"**{label}**")
                col.write(", ".join(result[key]) or "None")
            st.caption("The model combines word frequencies with how common each class was in training. "
                       "The strongest word contributions appear first.")

    with st.expander("How the model works"):
        st.write("The model splits English text into lowercase words and counts their occurrences. "
                 "It learns from labeled examples, ignores word order and skips unfamiliar words.")
        if stats:
            st.write(f"After removing duplicate word sequences, the app holds out about 20% of each class. "
                     f"On {stats['test']:,} held-out emails it flagged {stats['fp']} legitimate messages "
                     f"and missed {stats['fn']} spam messages.")
            st.write(f"Spam precision **{stats['precision']}** · Spam recall **{stats['recall']}**")
            st.caption("These scores describe historical messages. Modern inboxes may produce different results.")
        else:
            st.write("Practice mode uses eight spam and eight legitimate examples. No test score is available.")
        st.markdown("[Read about the Apache SpamAssassin corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html)")


if __name__ == "__main__":
    main()


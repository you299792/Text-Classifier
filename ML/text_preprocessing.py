import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for _p in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(_p, quiet=True)

CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "n't": " not",
    "'re": " are", "'ve": " have", "'ll": " will", "'d": " would", "'m": " am",
    "let's": "let us", "y'all": "you all", "ain't": "is not",
}
NEGATIONS = {"not", "no", "nor", "never", "neither", "none", "nothing", "nowhere", "without"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"\b(rt|qt)\b")
HASHTAG_RE = re.compile(r"#(\w+)")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACES_RE = re.compile(r"\s+")

def expand_contractions(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    for k in ("won't", "can't", "cannot", "let's", "y'all", "ain't"):
        text = text.replace(k, CONTRACTIONS[k])
    for k in ("n't", "'re", "'ve", "'ll", "'d", "'m"):
        text = text.replace(k, CONTRACTIONS[k])
    return text

def clean_text(text):
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = RT_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = expand_contractions(text)
    text = NON_ALPHA_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()

def preprocess(text):
    """raw text -> cleaned, tokenized, stopword-filtered, lemmatized string."""
    tokens = word_tokenize(clean_text(text))
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1 or t in NEGATIONS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)

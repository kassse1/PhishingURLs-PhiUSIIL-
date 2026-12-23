"""Central configuration: paths, dataset schema, feature sets, model/threshold settings.

Everything that encodes an *assumption about the dataset* lives here so it can be
checked and defended in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

# --------------------------------------------------------------------------------------
# Dataset schema (PhiUSIIL, UCI id 967). Checked at load time -> fail loudly if it differs.
# --------------------------------------------------------------------------------------
# ASSUMPTION (verified on the data, see reports/data_audit.md): in the original file
# label == 1 means LEGITIMATE and label == 0 means PHISHING (134,850 vs 100,945 rows,
# all label==1 URLs are "https://www.<domain>"). We train on an explicit target
# `is_phishing = 1 - label` so that the *positive class is phishing* and
# Recall/FPR have their usual security meaning.
LABEL_COL = "label"
LEGIT_LABEL_VALUE = 1
TARGET = "is_phishing"

ID_COLS = ["FILENAME"]                    # file id of the crawled page; leaks label (see audit)
TEXT_COLS = ["URL", "Domain", "TLD", "Title"]  # raw strings, not used directly as model input

NUMERIC_FEATURES = [
    # --- URL / domain lexical features (computed by dataset authors from the URL) ---
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex", "CharContinuationRate",
    "TLDLegitimateProb", "URLCharProb", "TLDLength", "NoOfSubDomain", "HasObfuscation",
    "NoOfObfuscatedChar", "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    # --- HTML content features (require fetching the page) ---
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive", "NoOfURLRedirect",
    "NoOfSelfRedirect", "HasDescription", "NoOfPopup", "NoOfiFrame", "HasExternalFormSubmit",
    "HasSocialNet", "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay",
    "Crypto", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]
EXPECTED_COLUMNS = ID_COLS + TEXT_COLS + NUMERIC_FEATURES + [LABEL_COL]

URL_LEXICAL_FEATURES = NUMERIC_FEATURES[:22]
CONTENT_FEATURES = NUMERIC_FEATURES[22:]

# Features that are (near-)perfect separators because of HOW the dataset was collected,
# not because of phishing semantics. Justified by the single-feature audit
# (reports/data_audit.md):
#  * URLSimilarityIndex == 100 for every legitimate URL (it is a similarity to the
#    authors' own list of legitimate URLs -> label-derived).
#  * IsHTTPS == 1 for every legitimate URL (legit URLs were all stored as https://www.).
#  * URL-length/char-count features are inflated by the constant "https://www." prefix
#    and by the fact that legitimate URLs never have a path.
SHORTCUT_FEATURES = [
    "URLSimilarityIndex", "IsHTTPS", "URLLength", "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "CharContinuationRate", "URLCharProb", "URLTitleMatchScore",
    # "www." artifact: the authors count "www" as a sub-domain and include it in the domain
    # length. Every legitimate URL has it, so NoOfSubDomain == 0 occurs only in phishing.
    "NoOfSubDomain", "DomainLength",
    # "no path" artifact: legitimate URLs never have a path/query, so these are always 0
    # for them and any non-zero value means phishing.
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
]

# Content-volume features: very strong here (single-feature AUC 0.96-0.99) because
# legitimate samples are complete home pages of popular sites. Plausible signal, but
# also a sampling bias -> evaluated via the `robust_no_size` ablation.
PAGE_SIZE_FEATURES = [
    "LineOfCode", "LargestLineLength", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]


@dataclass(frozen=True)
class FeatureSet:
    name: str
    description: str
    columns: list[str] = field(default_factory=list)
    # "dataset" -> take precomputed columns; "url_host" -> our own extractor on raw URL
    source: str = "dataset"


FEATURE_SETS: dict[str, FeatureSet] = {
    "full": FeatureSet(
        "full",
        "All 50 precomputed numeric features (URL + HTML content). Upper bound, "
        "contains dataset shortcuts.",
        NUMERIC_FEATURES,
    ),
    "robust": FeatureSet(
        "robust",
        "Full set minus SHORTCUT_FEATURES. Main model: forced to rely on page content and "
        "domain-level signals instead of collection artifacts.",
        [c for c in NUMERIC_FEATURES if c not in SHORTCUT_FEATURES],
    ),
    "robust_no_size": FeatureSet(
        "robust_no_size",
        "Ablation: robust set minus page-size/count features (LineOfCode, NoOf*Ref, NoOfImage, "
        "NoOfJS, NoOfCSS, LargestLineLength). Legit samples are full home pages, phishing "
        "pages are tiny -> checks how much the model hinges on page size alone.",
        [c for c in NUMERIC_FEATURES if c not in SHORTCUT_FEATURES and c not in PAGE_SIZE_FEATURES],
    ),
    "url_host": FeatureSet(
        "url_host",
        "Own lexical features of the HOSTNAME only (scheme, 'www.' and path removed). "
        "Needs nothing but a URL string -> used for live URLs in the demo.",
        [],  # filled in by phishguard.features.HOST_FEATURE_NAMES
        source="url_host",
    ),
}


@dataclass(frozen=True)
class TrainConfig:
    test_size_folds: int = 5        # 1/5 of domain groups -> held-out test set
    cv_folds: int = 5               # group CV inside train -> OOF scores for threshold choice
    target_fpr: float = 0.005       # max share of legitimate sites we accept to block (0.5%)
    min_recall: float = 0.90        # informative: flagged if the FPR target costs more recall
    random_state: int = RANDOM_STATE

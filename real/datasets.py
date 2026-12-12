"""Pinned Bottomless-real datasets (PLAN §9; verified at M0).

Every field below was read from the OpenML REST API on ``DATE_CHECKED`` (UTC):
``https://www.openml.org/api/v1/json/data/<id>`` (version, file id, md5, licence, default target),
``.../data/qualities/<id>`` (rows, classes, majority and minority class sizes, missing values) and
``.../data/features/<id>`` (feature types). Versions were found with
``https://www.openml.org/api/v1/json/data/list/data_name/<name>/status/all``. Upstream licences for the
UCI-sourced datasets were read from their UCI pages on the same date.

The md5 is OpenML's ``md5_checksum`` of the ARFF file served at ``url``; ``real.download`` refuses any file
that does not match it. The class sizes are OpenML's qualities for the raw file; ``real.check`` compares
the parsed labels against them, which checks the parser.

Task types (definition 1): classification, mostly binary. Two pinned datasets are multiclass in the source
(covertype 7 classes, jannis 4), so each has named target options with a recommended default. The default
is a recommendation; the researcher decides (see ``TARGET_DECISIONS``).

Versions that were considered and not pinned are listed in ``ALTERNATIVES``.
"""

from __future__ import annotations

from dataclasses import dataclass

DATE_CHECKED = "2026-10-03"
API_URL = "https://www.openml.org/api/v1/json/data/{id}"

RULE_KINDS = ("binary", "one_vs_rest", "majority_vs_rest", "top_k", "multiclass")


@dataclass(frozen=True)
class TargetRule:
    """How the raw label column becomes the task label y.

    - ``binary``: the source is binary; y = 1 for ``positive``.
    - ``one_vs_rest``: y = 1 for ``positive``, 0 for every other label (all rows kept).
    - ``majority_vs_rest``: as one_vs_rest with the most frequent raw label as positive (resolved on the data).
    - ``top_k``: keep rows of the k most frequent labels (ties by natural label order); y indexes the kept
      labels in natural order. k = 2 gives a binary task.
    - ``multiclass``: all labels; y indexes them in natural order.

    Natural order sorts labels that parse as numbers numerically, then the rest as strings.
    """

    kind: str
    positive: str | None = None
    k: int | None = None
    note: str = ""

    def __post_init__(self):
        if self.kind not in RULE_KINDS:
            raise ValueError(f"unknown target rule kind {self.kind!r}")
        if self.kind in ("binary", "one_vs_rest") and self.positive is None:
            raise ValueError(f"{self.kind} needs a positive label")
        if self.kind == "top_k" and (self.k is None or self.k < 2):
            raise ValueError("top_k needs k >= 2")


@dataclass(frozen=True)
class RealDataset:
    name: str
    openml_id: int
    version: int
    file_id: int
    target: str
    n_classes_raw: int
    expected_rows: int
    expected_majority: int  # OpenML MajorityClassSize of the raw label
    expected_minority: int  # OpenML MinorityClassSize of the raw label
    n_features: int  # excluding the target
    n_numeric: int
    n_nominal: int
    expected_missing_cells: int
    md5: str
    licence: str  # OpenML ``licence`` field
    upstream_licence: str
    target_options: dict[str, TargetRule]
    default_target: str
    caveats: tuple[str, ...] = ()
    date_checked: str = DATE_CHECKED
    required: bool = False  # never chosen as the spare
    source_url: str = ""  # overrides the OpenML download URL (tests only)

    @property
    def url(self) -> str:
        return self.source_url or f"https://openml.org/data/v1/download/{self.file_id}/{self.name}.arff"

    @property
    def meta_url(self) -> str:
        return API_URL.format(id=self.openml_id)

    def rule(self, option: str | None = None) -> TargetRule:
        option = option or self.default_target
        if option not in self.target_options:
            raise KeyError(f"{self.name}: unknown target option {option!r}; choose from {sorted(self.target_options)}")
        return self.target_options[option]


_UCI_CC_BY = "CC BY 4.0 (UCI page {uci})"

DATASETS: dict[str, RealDataset] = {d.name: d for d in [
    RealDataset(
        name="covertype", openml_id=1596, version=4, file_id=1601911, target="class", n_classes_raw=7,
        expected_rows=581_012, expected_majority=283_301, expected_minority=2_747,
        n_features=54, n_numeric=10, n_nominal=44, expected_missing_cells=0,
        md5="521cdee1fd153f0b4e912435633e7ff5", licence="Public",
        upstream_licence=_UCI_CC_BY.format(uci="https://archive.ics.uci.edu/dataset/31/covertype"),
        target_options={
            "type2_vs_rest": TargetRule("one_vs_rest", positive="2",
                                        note="cover type 2 (Lodgepole Pine) vs the other six, as in REUSE "
                                             "(arXiv 2609.33180 v2, §3.1 and App. B.1); keeps all rows; "
                                             "type 2 is also the majority class"),
            "top2": TargetRule("top_k", k=2, note="types 1 vs 2 only (the two most frequent), as in the "
                                                  "tabular-benchmark suite but without its class balancing"),
            "multiclass": TargetRule("multiclass", note="all 7 cover types"),
        },
        default_target="type2_vs_rest", required=True,
        caveats=("7 classes in the source; binarised as type 2 vs rest to match REUSE's Covertype protocol",
                 "44 of 54 features are one-hot wilderness/soil indicators"),
    ),
    RealDataset(
        name="MiniBooNE", openml_id=41150, version=1, file_id=19335523, target="signal", n_classes_raw=2,
        expected_rows=130_064, expected_majority=93_565, expected_minority=36_499,
        n_features=50, n_numeric=50, n_nominal=0, expected_missing_cells=0,
        md5="400fbfb8eaea0c1165ecedbafd517b98", licence="CC0",
        upstream_licence=_UCI_CC_BY.format(uci="https://archive.ics.uci.edu/dataset/199/miniboone+particle+identification"),
        target_options={"binary": TargetRule("binary", positive="True", note="signal (electron neutrino) = 1")},
        default_target="binary",
        caveats=("source file is ordered (all signal rows first), so draws shuffle",),
    ),
    RealDataset(
        name="higgs", openml_id=23512, version=2, file_id=2063675, target="class", n_classes_raw=2,
        expected_rows=98_050, expected_majority=51_827, expected_minority=46_223,
        n_features=28, n_numeric=28, n_nominal=0, expected_missing_cells=9,
        md5="1a216f3bb3f6a961b4023179fca78452", licence="Public",
        upstream_licence=_UCI_CC_BY.format(uci="https://archive.ics.uci.edu/dataset/280/higgs"),
        target_options={"binary": TargetRule("binary", positive="1", note="signal = 1")},
        default_target="binary",
        caveats=("PLAN names 'Higgs (OpenML v1)': v1 (id 4532) has the same 98,050 rows but a numeric class "
                 "column; v2 (id 23512, pinned) is the same data with the class fixed to nominal "
                 "(OpenML description of 23512)",
                 "one row has 9 missing values"),
    ),
    RealDataset(
        name="jannis", openml_id=41168, version=1, file_id=19335691, target="class", n_classes_raw=4,
        expected_rows=83_733, expected_majority=38_522, expected_minority=1_687,
        n_features=54, n_numeric=54, n_nominal=0, expected_missing_cells=0,
        md5="d746ee8959c97962216063096aa3be5f", licence="Public",
        upstream_licence="none stated (ChaLearn AutoML challenge, https://automl.chalearn.org/data)",
        target_options={
            "majority_vs_rest": TargetRule("majority_vs_rest",
                                           note="majority class (38,522 rows) vs the other three; keeps all "
                                                "rows; same construction as covertype type2_vs_rest"),
            "top2": TargetRule("top_k", k=2, note="the two most frequent classes only, as in the "
                                                  "tabular-benchmark suite but without its class balancing"),
            "top3": TargetRule("top_k", k=3, note="drop the smallest class (1,687 rows): a 3-class task"),
            "multiclass": TargetRule("multiclass", note="all 4 classes"),
        },
        default_target="majority_vs_rest",
        caveats=("4 classes in the source; binarised (default majority vs rest)",
                 "anonymised features (V1-V54) from the ChaLearn AutoML challenge"),
    ),
    RealDataset(
        name="adult", openml_id=1590, version=2, file_id=1595261, target="class", n_classes_raw=2,
        expected_rows=48_842, expected_majority=37_155, expected_minority=11_687,
        n_features=14, n_numeric=6, n_nominal=8, expected_missing_cells=6_465,
        md5="bb6510925e5d4b23d136715febb2cdf5", licence="Public",
        upstream_licence=_UCI_CC_BY.format(uci="https://archive.ics.uci.edu/dataset/2/adult"),
        target_options={"binary": TargetRule("binary", positive=">50K", note="income > 50K = 1")},
        default_target="binary",
        caveats=("missing values in workclass, occupation and native-country (6,465 cells in 3,620 rows)",),
    ),
    RealDataset(
        name="electricity", openml_id=151, version=1, file_id=2419, target="class", n_classes_raw=2,
        expected_rows=45_312, expected_majority=26_075, expected_minority=19_237,
        n_features=8, n_numeric=7, n_nominal=1, expected_missing_cells=0,
        md5="8ca97867d960ae029ae3a9ac2c923d34", licence="Public",
        upstream_licence="none stated (ELEC2, M. Harries; source page http://www.inescporto.pt/~jgama/ales/ales_5.html)",
        target_options={"binary": TargetRule("binary", positive="UP", note="price UP vs its 24 h moving average = 1")},
        default_target="binary",
        caveats=("ELEC2 is a time series (30-minute periods, May 1996 - Dec 1998) with a normalised date "
                 "feature; random draws ignore time order",
                 "the file is min-max normalised and its missing values were already imputed (Weka Normalize "
                 "and ReplaceMissingValues, named in its @relation line)"),
    ),
    RealDataset(
        name="bank-marketing", openml_id=1461, version=1, file_id=1586218, target="Class", n_classes_raw=2,
        expected_rows=45_211, expected_majority=39_922, expected_minority=5_289,
        n_features=16, n_numeric=7, n_nominal=9, expected_missing_cells=0,
        md5="b29d2eb78e508569fd41172c97bda00e", licence="Public",
        upstream_licence=_UCI_CC_BY.format(uci="https://archive.ics.uci.edu/dataset/222/bank+marketing"),
        target_options={"binary": TargetRule("binary", positive="2", note="'2' = subscribed a term deposit")},
        default_target="binary",
        caveats=("11.7% positives",
                 "V12 is the last call's duration, which is only known once the call has happened"),
    ),
]}

# Recommendation for the spare (PLAN §9: "pick 6, with 1 spare"). The check walks this order and makes the
# first dataset that passes every hard check the spare; the other six are primary. A recommendation only.
SPARE_PREFERENCE: tuple[tuple[str, str], ...] = (
    ("bank-marketing", "11.7% positives: a 200-row validation set holds about 23 positives, so accuracy deltas "
                       "are coarse; V12 (call duration) is known only after the outcome; smallest dataset"),
    ("electricity", "a time series sampled as if i.i.d.; only 8 features"),
    ("adult", "missing values the starter must handle; a strong linear baseline may leave little headroom"),
    ("jannis", "needs a binarisation decision; anonymised features"),
)

TARGET_DECISIONS = {  # decided by the researcher on 2026-10-04: the defaults below
    "covertype": "decided type2_vs_rest (REUSE comparability, all rows, 49/51 balance); alternatives top2, multiclass",
    "jannis": "decided majority_vs_rest (same construction as covertype, all rows, 46/54 balance); "
              "alternatives top2, top3 (a real 3-class task for definition 1), multiclass",
}

# Considered and not pinned (same API, same date). Row counts from OpenML qualities.
ALTERNATIVES = {
    "covertype": [
        {"id": 150, "version": 3, "rows": 581_012, "why_not": "MOA copy with features normalised to [0, 1]; "
                                                             "1596 is the raw UCI version"},
        {"id": 293, "version": 2, "rows": 581_012, "why_not": "LIBSVM covtype.binary (type 2 vs rest, scaled, "
                                                             "sparse ARFF)"},
        {"id": 44159, "version": 13, "rows": 423_680, "why_not": "tabular-benchmark suite: types 1 vs 2, "
                                                                "balanced by subsampling; not REUSE's task"},
    ],
    "MiniBooNE": [{"id": 44128, "version": 6, "rows": 72_998, "why_not": "tabular-benchmark suite: balanced "
                                                                        "by subsampling"}],
    "higgs": [
        {"id": 4532, "version": 1, "rows": 98_050, "why_not": "same data as 23512 but the class is numeric"},
        {"id": 44129, "version": 7, "rows": 940_160, "why_not": "tabular-benchmark suite: a different, larger "
                                                               "subset of UCI HIGGS"},
    ],
    "jannis": [{"id": 44131, "version": 5, "rows": 57_580, "why_not": "tabular-benchmark suite: two largest "
                                                                     "classes, balanced by subsampling"}],
    "adult": [
        {"id": 179, "version": 1, "rows": 48_842, "why_not": "numeric features discretised (2 numeric, 13 nominal)"},
        {"id": 43898, "version": 3, "rows": 48_790, "why_not": "a later re-upload with 52 fewer rows; provenance "
                                                              "not checked"},
    ],
    "electricity": [{"id": 44120, "version": 12, "rows": 38_474, "why_not": "tabular-benchmark suite: balanced "
                                                                           "by subsampling; 38,474 - 7,000 < 35,000 "
                                                                           "fails the test-pool rule (with V')"}],
    "bank-marketing": [{"id": 44126, "version": 8, "rows": 10_578, "why_not": "tabular-benchmark suite: "
                                                                             "balanced, numeric features only; "
                                                                             "too small for a 35k test pool"}],
}

SOURCES = {
    "openml_api": "https://www.openml.org/api/v1/json/data/<id> (and /data/qualities/<id>, /data/features/<id>)",
    "reuse_covertype": "https://arxiv.org/html/2609.33180v2 (§3.1; App. B.1: 'we label cover type 2 as positive')",
    "tabular_benchmark": "https://arxiv.org/html/2207.08815v1 (Grinsztajn et al.: binarise by the two most "
                         "numerous classes, balance, drop rows with missing values)",
}


def get(name: str) -> RealDataset:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; pinned: {sorted(DATASETS)}")
    return DATASETS[name]

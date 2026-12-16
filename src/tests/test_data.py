import numpy as np
import pandas as pd
import pytest

from stroke_exp.data import TabularPreprocessor, class_weights


def _df():
    return pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 100.0],
        "b": [10.0, 10.0, 10.0, np.nan, 10.0],
        "race": ["WHITE", "BLACK", None, "WHITE", "ASIAN"],
        "flag": [1.0, 0.0, np.nan, 1.0, 1.0],
        "gender": ["M", "F", "M", None, "F"],
    })


def test_preprocessor_fit_on_train_only():
    df = _df()
    prep = TabularPreprocessor(["a", "b"], ["race", "flag", "gender"]).fit(df.iloc[:4])
    assert prep.medians_["a"] == 2.0  # median of 1, 2, 4 (row 4 not in training)
    xn, xc = prep.transform(df)
    assert not np.isnan(xn).any()
    # imputed value equals the median -> z-score of the median
    assert xn[2, 0] == pytest.approx((2.0 - prep.means_["a"]) / prep.stds_["a"])
    # constant column: std replaced by 1, no division by zero
    assert np.allclose(xn[:, 1], 0.0)
    assert prep.cardinalities == [2, 2, 2]  # ASIAN unseen in training
    assert prep.categories_["race"] == ["BLACK", "WHITE"]
    assert prep.categories_["flag"] == ["0", "1"]
    # missing -> mode; unseen category -> mode
    assert xc[2, 0] == prep.categories_["race"].index("WHITE")
    assert xc[4, 0] == prep.categories_["race"].index("WHITE")
    assert xc[2, 1] == prep.categories_["flag"].index("1")
    assert xc.dtype == np.int64 and xn.dtype == np.float32


def test_preprocessor_one_hot():
    df = _df()
    prep = TabularPreprocessor(["a", "b"], ["race", "flag"]).fit(df)
    xn, xc = prep.transform(df)
    oh = prep.one_hot(xn, xc)
    names = prep.one_hot_names()
    assert oh.shape == (5, 2 + 3 + 1) and len(names) == oh.shape[1]
    assert names[2:5] == ["race=ASIAN", "race=BLACK", "race=WHITE"] and names[5] == "flag=1"
    assert np.allclose(oh[:, 2:5].sum(1), 1)


def test_preprocessor_rejects_all_missing():
    df = _df()
    df["a"] = np.nan
    with pytest.raises(ValueError):
        TabularPreprocessor(["a"], ["race"]).fit(df)


def test_class_weights_formula():
    y = np.array([1, 0, 0, 0])
    ap, an = class_weights(y)
    assert ap == pytest.approx(4 / 2) and an == pytest.approx(4 / 6)
    with pytest.raises(ValueError):
        class_weights(np.zeros(3))


def _temporal_cohort(tmp_path):
    import json
    from stroke_exp.data import Cohort
    n = 40
    df = pd.DataFrame({"hadm_id": np.arange(n) + 100, "subject_id": np.arange(n) // 2, "stroke": np.arange(n) % 2,
                       "anchor_year_group": np.where(np.arange(n) // 2 < 15, "2008 - 2010", "2017 - 2019")})
    c = Cohort("toy", df, [], [])
    ids = df.hadm_id.to_numpy()
    split = {"train": ids[:24].tolist(), "val": ids[24:30].tolist(), "test": ids[30:].tolist()}
    d = tmp_path / "toy"
    d.mkdir()
    (d / "splits_temporal.json").write_text(json.dumps({"kind": "temporal", "test_periods": ["2017 - 2019"],
                                                        "folds": {"0": split}}))
    return c, d, split


def test_temporal_split_loads_and_checks(tmp_path):
    import json
    from stroke_exp.data import load_temporal_split
    c, d, split = _temporal_cohort(tmp_path)
    f = load_temporal_split(c, tmp_path)
    assert list(f.test) == list(range(30, 40)) and len(f.train) == 24 and len(f.val) == 6
    bad = dict(split, val=split["val"][:-1], train=split["train"] + split["val"][-1:])  # still valid
    bad["test"], bad["train"] = split["test"][:-1], bad["train"] + split["test"][-1:]  # a 2017 row in train
    (d / "splits_temporal.json").write_text(json.dumps({"kind": "temporal", "test_periods": ["2017 - 2019"],
                                                        "folds": {"0": bad}}))
    with pytest.raises(ValueError):
        load_temporal_split(c, tmp_path)
    leak = dict(split, train=split["train"][:-1], val=split["val"] + split["train"][-1:])  # patient 11 in two parts
    (d / "splits_temporal.json").write_text(json.dumps({"kind": "temporal", "test_periods": ["2017 - 2019"],
                                                        "folds": {"0": leak}}))
    with pytest.raises(ValueError):
        load_temporal_split(c, tmp_path)

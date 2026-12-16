import pytest

from bns.knowledge import staging as s


# ---- lung TNM 9: the four cells that moved from the 8th edition (TNM9_LUNG section 1.3)
@pytest.mark.parametrize("t,n,expected", [
    ("T1a", "N1", "IIA"), ("T1c", "N1", "IIA"),      # was IIB
    ("T1b", "N2a", "IIB"),                            # was IIIA
    ("T2a", "N2b", "IIIB"), ("T2b", "N2b", "IIIB"),   # was IIIA
    ("T3", "N2a", "IIIA"),                            # was IIIB
])
def test_tnm9_moved_cells(t, n, expected):
    assert s.lung_stage(t, n, "M0") == expected


@pytest.mark.parametrize("t,n,expected", [
    ("T1a", "N0", "IA1"), ("T1b", "N0", "IA2"), ("T1c", "N0", "IA3"), ("T2a", "N0", "IB"),
    ("T2b", "N0", "IIA"), ("T3", "N0", "IIB"), ("T4", "N0", "IIIA"),
    ("T2a", "N1", "IIB"), ("T3", "N1", "IIIA"), ("T4", "N1", "IIIA"),
    ("T1a", "N2b", "IIIA"), ("T2a", "N2a", "IIIA"), ("T4", "N2a", "IIIB"), ("T3", "N2b", "IIIB"),
    ("T2b", "N3", "IIIB"), ("T3", "N3", "IIIC"), ("T4", "N3", "IIIC"),
])
def test_tnm_unchanged_cells(t, n, expected):
    assert s.lung_stage(t, n, "M0") == expected


def test_m_categories_and_stage_iv():
    assert s.lung_m([]) == "M0"
    assert s.lung_m([{"site": "pleural effusion", "count": 1}]) == "M1a"
    assert s.lung_m([{"site": "brain", "count": 1}]) == "M1b"
    assert s.lung_m([{"site": "liver", "count": 3}]) == "M1c1"
    assert s.lung_m([{"site": "liver", "count": 1}, {"site": "bone", "count": 1}]) == "M1c2"
    assert s.lung_stage("T1a", "N0", "M1a") == "IVA"
    assert s.lung_stage("T1a", "N0", "M1b") == "IVA"
    assert s.lung_stage("T1a", "N0", "M1c1") == s.lung_stage("T4", "N3", "M1c2") == "IVB"


def test_lung_t_cutoffs_and_descriptors():
    assert [s.lung_t(x) for x in (10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 70, 71)] == \
        ["T1a", "T1b", "T1b", "T1c", "T1c", "T2a", "T2a", "T2b", "T2b", "T3", "T3", "T4"]
    assert s.lung_t(15, ["chest_wall_invasion"]) == "T3"
    assert s.lung_t(15, ["mediastinal_invasion"]) == "T4"
    assert s.lung_t(60, ["visceral_pleural_invasion"]) == "T3"  # descriptor never lowers T


def test_lung_n_stations():
    assert s.lung_n([], "R") == "N0"
    assert s.lung_n(["10R"], "R") == "N1"
    assert s.lung_n(["4R"], "R") == "N2a"
    assert s.lung_n(["7"], "L") == "N2a"        # subcarinal counts for either side
    assert s.lung_n(["4R", "7"], "R") == "N2b"
    assert s.lung_n(["4L"], "R") == "N3"         # contralateral mediastinal
    assert s.lung_n(["10L"], "R") == "N3"        # contralateral hilar
    assert s.lung_n(["1R"], "R") == "N3"         # supraclavicular
    assert s.lung_n(["5"], "L") == "N2a"         # aortopulmonary is left-sided
    with pytest.raises(ValueError):
        s.lung_n(["station X"], "R")


@pytest.mark.parametrize("t,n,m,expected", [
    ("T1c", "N0", "M0", "IA"), ("T1b", "N1", "M0", "IIA"), ("T2", "N0", "M0", "IIA"),
    ("T2", "N1", "M0", "IIB"), ("T3", "N0", "M0", "IIB"), ("T2", "N2", "M0", "IIIA"),
    ("T3", "N1", "M0", "IIIA"), ("T4", "N0", "M0", "IIIB"), ("T1c", "N3", "M0", "IIIC"),
    ("T1a", "N0", "M1", "IV"),
])
def test_breast_ajcc8_anatomic(t, n, m, expected):
    assert s.breast_stage(t, n, m) == expected


def test_breast_t_and_n():
    assert [s.breast_t(x) for x in (1, 5, 10, 20, 50, 51)] == ["T1mi", "T1a", "T1b", "T1c", "T2", "T3"]
    assert s.breast_t(10, skin_or_chest_wall=True) == "T4"
    assert s.breast_n([{"region": "axillary", "fixed": False}]) == "N1"
    assert s.breast_n([{"region": "axillary", "fixed": True}]) == "N2"
    assert s.breast_n([{"region": "internal mammary"}]) == "N2"
    assert s.breast_n([{"region": "internal mammary"}, {"region": "axillary"}]) == "N3"
    assert s.breast_n([{"region": "supraclavicular"}]) == "N3"

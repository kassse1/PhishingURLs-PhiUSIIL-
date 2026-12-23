import pytest

from phishguard.data import registered_domain
from phishguard.features import HOST_FEATURE_NAMES, extract_host_features, host_features, url_to_host


@pytest.mark.parametrize("url,host", [
    ("https://www.Example.com/path?q=1", "example.com"),
    ("HTTP://user:pw@login.bank.co.uk:8080/x", "login.bank.co.uk"),
    ("example.org", "example.org"),
    ("https://abc.web.app/", "abc.web.app"),
    ("http://192.168.0.1/admin", "192.168.0.1"),
])
def test_url_to_host(url, host):
    assert url_to_host(url) == host


@pytest.mark.parametrize("host,reg", [
    ("www.example.com", "example.com"),
    ("a.b.example.co.uk", "example.co.uk"),
    ("abc.web.app", "web.app"),
    ("example.com", "example.com"),
])
def test_registered_domain(host, reg):
    assert registered_domain(host) == reg


def test_path_and_scheme_do_not_change_features():
    # the whole point of url_host: collection artifacts (scheme, www, path) are invisible
    a = host_features("https://www.example.com")
    b = host_features("http://example.com/very/long/path/login.php?x=1")
    assert a == b


def test_host_features_values():
    f = host_features("http://xn--pple-43d.secure-login1.example.top/")
    assert f["host_has_punycode"] == 1
    assert f["host_n_sub_labels"] == 2
    assert f["host_tld"] == "top"
    assert f["host_n_hyphens"] == 4  # xn--, pple-43d, secure-login1
    assert f["host_n_suspicious_words"] >= 2  # secure, login
    ip = host_features("http://10.0.0.1/x")
    assert ip["host_is_ip"] == 1 and ip["host_tld"] == "<ip>"


def test_extract_frame_columns():
    X = extract_host_features(["https://a.com", "http://b.c.net/x"])
    assert list(X.columns) == HOST_FEATURE_NAMES + ["host_tld"]
    assert len(X) == 2


def test_robust_set_has_no_url_format_artifacts():
    # Only these URL-derived columns do not depend on scheme, "www." or path.
    from phishguard import config as C
    allowed = {"IsDomainIP", "TLDLegitimateProb", "TLDLength"}
    for fs in ("robust", "robust_no_size"):
        used = set(C.FEATURE_SETS[fs].columns) & set(C.URL_LEXICAL_FEATURES)
        assert used == allowed

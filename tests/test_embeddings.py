import numpy as np

from support_assistant.embeddings import TfidfEmbeddings, get_embeddings

CORPUS = [
    "Reset your password from the sign-in page using the emailed link.",
    "We accept Visa, Mastercard, and PayPal for billing.",
    "The Pro plan includes two terabytes of cloud storage.",
    "Enable two-factor authentication with an authenticator app.",
]


def test_tfidf_encode_is_l2_normalized():
    emb = TfidfEmbeddings().fit(CORPUS)
    vecs = emb.encode(CORPUS)
    assert vecs.shape[0] == len(CORPUS)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_tfidf_is_deterministic():
    emb = TfidfEmbeddings().fit(CORPUS)
    a = emb.encode(["how do I reset my password"])
    b = emb.encode(["how do I reset my password"])
    assert np.allclose(a, b)


def test_encode_before_fit_raises():
    import pytest

    with pytest.raises(RuntimeError):
        TfidfEmbeddings().encode(["x"])


def test_factory_returns_tfidf_when_requested():
    assert isinstance(get_embeddings("tfidf"), TfidfEmbeddings)

from agents import scout


def test_resolve_ncbi_metadata_for_pubmed(monkeypatch):
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><ArticleTitle>T</ArticleTitle><Journal><Title>Example Journal</Title></Journal><PubDate><Year>2025</Year></PubDate></Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType=\"doi\">10.1000/example</ArticleId></ArticleIdList></PubmedData></PubmedArticle>
</PubmedArticleSet>"""

    class Response:
        text = xml.decode()

        def raise_for_status(self):
            return None

    def fake_request(url, params, timeout):
        return Response()

    monkeypatch.setattr(scout.requests, "get", fake_request)
    monkeypatch.setattr(scout.time, "sleep", lambda _: None)

    metadata = scout.resolve_ncbi_metadata("https://pubmed.ncbi.nlm.nih.gov/12345678/")

    assert metadata == {
        "year": 2025,
        "venue": "Example Journal",
        "doi": "10.1000/example",
        "pub_types": [],
    }

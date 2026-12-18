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


def test_fetch_pubmed_parses_xml(monkeypatch):
    xml = b"""<PubmedArticleSet><PubmedArticle>
<MedlineCitation><PMID>111</PMID><Article>
<Journal><JournalIssue><PubDate><MedlineDate>2023 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>J Sport</Title></Journal>
<ArticleTitle>Creatine and <i>strength</i></ArticleTitle>
<Abstract><AbstractText Label="METHODS">RCT.</AbstractText><AbstractText Label="RESULTS">Improved.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="pubmed">111</ArticleId></ArticleIdList>
<ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.1/other</ArticleId></ArticleIdList></Reference></ReferenceList>
</PubmedData></PubmedArticle></PubmedArticleSet>"""

    class Search:
        def json(self):
            return {"esearchresult": {"idlist": ["111"]}}

    class Fetch:
        content = xml

    monkeypatch.setattr(
        scout, "_ncbi_request",
        lambda url, params: Search() if "esearch" in url else Fetch(),
    )

    [source] = scout.fetch_pubmed("creatine")

    assert source.title == "Creatine and strength"
    assert source.content == "METHODS: RCT. RESULTS: Improved."
    assert source.year == 2023
    assert source.venue == "J Sport"
    assert source.doi is None
    assert source.pub_types == ["Randomized Controlled Trial"]

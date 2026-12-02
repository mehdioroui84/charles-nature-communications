"""PubMed integration helpers."""

import re
import xml.etree.ElementTree as ET
from typing import Dict

import requests

from ..logging_utils import logger


def parse_pubmed_article(article_elem) -> Dict[str, str]:
    pmid_elem = article_elem.find(".//PMID")
    pmid = pmid_elem.text if pmid_elem is not None else "Unknown"

    title_elem = article_elem.find(".//ArticleTitle")
    title = title_elem.text if title_elem is not None else "No title"
    title = re.sub(r"\s+", " ", title.strip()) if title else "No title"

    journal_elem = article_elem.find(".//Journal/Title")
    journal = journal_elem.text if journal_elem is not None else "Unknown"

    year_elem = article_elem.find(".//PubDate/Year")
    year = year_elem.text if year_elem is not None else "Unknown"

    author_elems = article_elem.findall(".//Author")
    authors = []
    for author in author_elems[:3]:
        last_name = author.find("LastName")
        first_name = author.find("ForeName")
        if last_name is not None:
            name = last_name.text
            if first_name is not None:
                name += f" {first_name.text}"
            authors.append(name)
    author_str = ", ".join(authors) + (" et al." if len(author_elems) > 2 else "")

    abstract_elem = article_elem.find(".//Abstract")
    abstract = "Not available"
    if abstract_elem is not None:
        abstract_texts = abstract_elem.findall(".//AbstractText")
        if len(abstract_texts) == 1 and abstract_texts[0].text:
            abstract = abstract_texts[0].text
        elif len(abstract_texts) > 1:
            sections = []
            for section in abstract_texts:
                label = section.get("Label", "")
                text = section.text if section.text else ""
                if text:
                    sections.append(f"{label}: {text}" if label else text)
            abstract = " | ".join(sections)
        if abstract != "Not available":
            abstract = re.sub(r"\s+", " ", abstract.strip())

    return {
        "pmid": pmid,
        "title": title,
        "journal": journal,
        "year": year,
        "authors": author_str,
        "abstract": abstract,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }


def search_pubmed(query: str, max_results: int = 200) -> str:
    max_results = min(max_results, 200)
    logger.log_agent_io("PUBMED_TOOL", query, "", "SEARCH_START")

    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "xml",
        "sort": "relevance",
    }

    try:
        search_response = requests.get(search_url, params=search_params, timeout=10)
        search_response.raise_for_status()
        search_root = ET.fromstring(search_response.content)
        pmid_list = [pmid.text for pmid in search_root.findall(".//Id")]

        if not pmid_list:
            result = f"No PubMed articles found for query: {query}"
            logger.log_agent_io("PUBMED_TOOL", "", result, "SEARCH_COMPLETE")
            return result

        total_count = search_root.find(".//Count")
        total_found = total_count.text if total_count is not None else "unknown"

        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            "db": "pubmed",
            "id": ",".join(pmid_list),
            "retmode": "xml",
            "rettype": "medline",
        }

        fetch_response = requests.get(fetch_url, params=fetch_params, timeout=15)
        fetch_response.raise_for_status()
        fetch_root = ET.fromstring(fetch_response.content)

        articles = []
        for article_elem in fetch_root.findall(".//PubmedArticle"):
            try:
                article_data = parse_pubmed_article(article_elem)
                articles.append(article_data)
            except Exception:
                continue

        result_lines = [
            f"PubMed Search Results for: {query}",
            f"Total found: {total_found}, Retrieved: {len(articles)}",
            "=" * 60,
        ]

        for i, article in enumerate(articles, 1):
            result_lines.extend([
                f"\n[{i}] PMID: {article['pmid']}",
                f"Title: {article['title']}",
                f"Authors: {article['authors']}",
                f"Journal: {article['journal']} ({article['year']})",
                f"Abstract: {article['abstract'][:1000]}{'...' if len(article['abstract']) > 100 else ''}",
                f"URL: {article['url']}",
                "-" * 40,
            ])

        result = "\n".join(result_lines)
        logger.log_agent_io("PUBMED_TOOL", "", f"Retrieved {len(articles)} articles", "SEARCH_COMPLETE")
        return result

    except Exception as e:
        error_msg = f"Error searching PubMed: {str(e)}"
        logger.log_agent_io("PUBMED_TOOL", "", error_msg, "SEARCH_ERROR")
        return error_msg

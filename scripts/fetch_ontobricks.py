"""Download the ontologies Databricks Ontobricks imports, as its own code names them.

Ontobricks (github.com/databrickslabs/ontobricks) bundles no ontologies: it has
one RDF test fixture and four import services that fetch from upstream URLs. The
catalogs below mirror those services as of master, so that what gets scored is
what a Ontobricks user would actually load:

    src/back/core/industry/{fibo,cdisc,iof,fhir}/*ImportService.py
    src/back/core/industry/constants.py

FIBO is fetched per module and merged per domain, including FND, because
FiboImportService._collect_module_paths adds the foundational domain to every
selection. The other three are single files the user picks from a list.

Usage:
    uv run python scripts/fetch_ontobricks.py --dest benchmarks/data/ontobricks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rdflib import Graph

log = logging.getLogger("fetch_ontobricks")

FIBO_BASE = "https://spec.edmcouncil.org/fibo/ontology/master/latest"
CDISC_SCHEMAS = "https://raw.githubusercontent.com/phuse-org/rdf.cdisc.org/master/schemas"
CDISC_STD = "https://raw.githubusercontent.com/phuse-org/rdf.cdisc.org/master/std"
IOF_BASE = "https://raw.githubusercontent.com/iofoundry/ontology/master"
FHIR_BASE = "https://hl7.org/fhir/R5"

FIBO_FND = [
    "FND/AgentsAndPeople/Agents",
    "FND/AgentsAndPeople/People",
    "FND/Parties/Parties",
    "FND/Relations/Relations",
    "FND/Agreements/Agreements",
    "FND/Agreements/Contracts",
    "FND/DatesAndTimes/FinancialDates",
    "FND/DatesAndTimes/BusinessDates",
    "FND/Organizations/FormalOrganizations",
    "FND/Places/Addresses",
    "FND/Places/Facilities",
    "FND/Places/VirtualPlaces",
    "FND/Accounting/CurrencyAmount",
    "FND/Law/LegalCapacity",
    "FND/Law/LegalCore",
]

FIBO_DOMAINS: dict[str, list[str]] = {
    "FND": [],
    "BE": [
        "BE/LegalEntities/LegalPersons",
        "BE/LegalEntities/CorporateBodies",
        "BE/LegalEntities/FormalBusinessOrganizations",
        "BE/FunctionalEntities/FunctionalEntities",
        "BE/FunctionalEntities/Publishers",
        "BE/GovernmentEntities/GovernmentEntities",
        "BE/OwnershipAndControl/OwnershipParties",
        "BE/OwnershipAndControl/ControlParties",
        "BE/OwnershipAndControl/CorporateOwnership",
    ],
    "FBC": [
        "FBC/ProductsAndServices/FinancialProductsAndServices",
        "FBC/ProductsAndServices/ClientsAndAccounts",
        "FBC/FunctionalEntities/FinancialServicesEntities",
        "FBC/FunctionalEntities/Markets",
        "FBC/FunctionalEntities/RegulatoryAgencies",
        "FBC/FunctionalEntities/BusinessRegistries",
        "FBC/FinancialInstruments/FinancialInstruments",
        "FBC/FinancialInstruments/InstrumentPricing",
    ],
    "LOAN": [
        "LOAN/LoansGeneral/Loans",
        "LOAN/LoansGeneral/LoanApplications",
        "LOAN/RealEstateLoans/Mortgages",
    ],
    "SEC": [
        "SEC/Securities/SecuritiesListings",
        "SEC/Securities/SecuritiesClassification",
        "SEC/Securities/SecuritiesIssuance",
        "SEC/Equities/EquityInstruments",
        "SEC/Debt/Bonds",
        "SEC/Debt/DebtInstruments",
        "SEC/Funds/Funds",
        "SEC/Funds/CollectiveInvestmentVehicles",
    ],
    "DER": [
        "DER/DerivativesContracts/DerivativesBasics",
        "DER/DerivativesContracts/Options",
        "DER/DerivativesContracts/FuturesAndForwards",
        "DER/DerivativesContracts/Swaps",
        "DER/DerivativesContracts/CommoditiesContracts",
        "DER/DerivativesContracts/CurrencyContracts",
    ],
}

SINGLE_FILES: dict[str, str] = {
    "cdisc_meta_model_schema": f"{CDISC_SCHEMAS}/meta-model-schema.owl",
    "cdisc_ct_schema": f"{CDISC_SCHEMAS}/ct-schema.owl",
    "cdisc_schema": f"{CDISC_SCHEMAS}/cdisc-schema.owl",
    "cdisc_sdtm_1_2": f"{CDISC_STD}/sdtm-1-2.ttl",
    "cdisc_sdtm_1_3": f"{CDISC_STD}/sdtm-1-3.ttl",
    "cdisc_sdtmig_3_1_2": f"{CDISC_STD}/sdtmig-3-1-2.ttl",
    "cdisc_sdtmig_3_1_3": f"{CDISC_STD}/sdtmig-3-1-3.ttl",
    "cdisc_cdash_1_1": f"{CDISC_STD}/cdash-1-1.ttl",
    "cdisc_sendig_3_0": f"{CDISC_STD}/sendig-3-0.ttl",
    "cdisc_adam_2_1": f"{CDISC_STD}/adam-2-1.ttl",
    "cdisc_adamig_1_0": f"{CDISC_STD}/adamig-1-0.ttl",
    "iof_annotation_vocabulary": f"{IOF_BASE}/core/meta/AnnotationVocabulary.rdf",
    "iof_core": f"{IOF_BASE}/core/Core.rdf",
    "iof_maintenance": f"{IOF_BASE}/maintenance/Maintenance.rdf",
    "iof_supplychain": f"{IOF_BASE}/supplychain/SupplyChain.rdf",
    "fhir_r5": f"{FHIR_BASE}/fhir.ttl",
}

# A generic client name: the upstream servers get no project or user detail.
HEADERS = {"User-Agent": "ontology-evaluation-client/1.0", "Accept": "text/turtle, */*"}


def fetch(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    if body[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise ValueError(f"{url} returned HTML, not RDF")
    return body


def fetch_fibo_module(path: str) -> tuple[str, bytes | None, str | None]:
    """Try .rdf then .ttl, which is what FiboImportService._fetch_module does."""
    last = ""
    for suffix, _fmt in ((".rdf", "xml"), (".ttl", "turtle")):
        try:
            return path, fetch(f"{FIBO_BASE}/{path}{suffix}"), None
        except (urllib.error.URLError, ValueError, OSError) as exc:
            last = f"{path}{suffix}: {exc}"
    return path, None, last


def build_fibo_domain(key: str, dest: Path) -> dict[str, object]:
    """Merge FND plus the domain's own modules into one Turtle file."""
    paths = FIBO_FND + FIBO_DOMAINS[key]
    graph = Graph()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for path, body, error in pool.map(fetch_fibo_module, paths):
            if body is None:
                failures.append(error or path)
                continue
            fmt = "turtle" if body.lstrip().startswith((b"@", b"#")) else "xml"
            try:
                graph.parse(data=body, format=fmt)
            except Exception as exc:  # one bad module must not stop the merge
                failures.append(f"{path}: parse failed: {exc}")
    out = dest / f"fibo_{key.lower()}.ttl"
    graph.serialize(destination=out, format="turtle")
    return {
        "key": f"fibo_{key.lower()}",
        "family": "FIBO",
        "unit": f"{key} domain merged with FND ({len(paths)} modules)",
        "path": str(out),
        "triples": len(graph),
        "modules_requested": len(paths),
        "modules_failed": failures,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def save_single(key: str, url: str, dest: Path) -> dict[str, object]:
    suffix = Path(url).suffix or ".ttl"
    out = dest / f"{key}{suffix}"
    body = fetch(url)
    out.write_bytes(body)
    return {
        "key": key,
        "family": key.split("_")[0].upper(),
        "unit": url.rsplit("/", 1)[-1],
        "path": str(out),
        "source_url": url,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }


CDISC_SCHEMA_KEYS = ("cdisc_meta_model_schema", "cdisc_ct_schema", "cdisc_schema")


def build_cdisc_merged(dest: Path, entries: list[dict[str, Any]]) -> list[dict[str, object]]:
    """Merge each CDISC standard with the three schema files it needs.

    The std files declare no owl:Class at all. Every subject is typed against a
    ``cdiscs:`` class that lives in ``std/schema``, which the std file reaches by
    ``owl:imports``. Scored alone with imports unresolved, the entity set is
    empty and all four metrics are correctly unavailable. CdiscImportService
    fetches the schemas alongside the standards, so the merged graph is the unit
    a Ontobricks user actually loads.
    """
    by_key = {e["key"]: e for e in entries if "path" in e}
    schemas = Graph()
    for key in CDISC_SCHEMA_KEYS:
        entry = by_key.get(key)
        if entry is not None:
            schemas.parse(str(entry["path"]))

    merged: list[dict[str, object]] = []
    for key, entry in by_key.items():
        if not key.startswith("cdisc_") or key in CDISC_SCHEMA_KEYS:
            continue
        graph = Graph()
        for triple in schemas:
            graph.add(triple)
        graph.parse(str(entry["path"]))
        out = dest / f"{key}_with_schemas.ttl"
        graph.serialize(destination=out, format="turtle")
        merged.append(
            {
                "key": f"{key}_with_schemas",
                "family": "CDISC",
                "unit": f"{entry['unit']} merged with the 3 CDISC schemas",
                "path": str(out),
                "triples": len(graph),
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            }
        )
        log.info("%-34s %6d triples", merged[-1]["key"], merged[-1]["triples"])
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("benchmarks/data/ontobricks"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.dest.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, object]] = []
    for key in FIBO_DOMAINS:
        log.info("FIBO %s", key)
        entries.append(build_fibo_domain(key, args.dest))
        last = entries[-1]
        log.info("  %s triples, %s module failures", last["triples"], len(last["modules_failed"]))

    for key, url in SINGLE_FILES.items():
        try:
            entries.append(save_single(key, url, args.dest))
            log.info("%-28s %8d bytes", key, entries[-1]["bytes"])
        except Exception as exc:  # record and carry on
            log.warning("%-28s FAILED: %s", key, exc)
            entries.append({"key": key, "source_url": url, "error": str(exc)})

    log.info("merging CDISC standards with their schemas")
    entries.extend(build_cdisc_merged(args.dest, entries))

    index = args.dest / "index.json"
    index.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
    log.info("wrote %s", index)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Worked example: synthetic insurance ontology

`insurance.ttl` is a small, **deliberately imperfect** insurance domain ontology
built to exercise every branch of the four metrics. It is not a real insurance
ontology and must not be used for underwriting.

```bash
uv run wiseowl evaluate examples/insurance/insurance.ttl --device cpu --output runs
```

## Observed scores

| Metric | Score | Why |
|---|---|---|
| Well-Described | **9.60** | 48 of 50 entities carry a qualifying annotation |
| Well-Defined | **5.50** | 41 of 50 have definition text; relevance averages 0.50 |
| Connection | **4.61** | 21 of 50 entities take part in no object-property relationship |
| Hierarchical Breadth | **7.00** | depth 4 (target 5), mean branching 2.07 (target 3) |
| **Overall** | **6.68** | |

Graph: 261 triples, 32 classes, 18 individuals, N = 50, 10 object properties,
7 restrictions, 29 hierarchy edges (22 asserted `rdfs:subClassOf`, 7 heuristic).

The overall score lands in the same band as the paper's published ontologies
(5.22–8.43), which is the point: a plausible mid-quality ontology.

## What each deliberate gap demonstrates

| Construct | Entity | Metric effect |
|---|---|---|
| No annotations at all | `:Endorsement`, `:Subsidence` | the only two entities scoring 0 on Well-Described |
| Label but no definition | `:Broker`, `:appliesExclusion` | described, but 0 on Well-Defined |
| Locally declared `owl:AnnotationProperty` | `:regulatoryNote` on `:Policy` | counts for Well-Described (category A) |
| `skos:prefLabel` beside `rdfs:label` | `:Policy` | exercises the label priority chain |
| Multiple definition predicates | several classes | exercises deterministic concatenation (B-DEF-03) |
| `owl:Restriction` with `someValuesFrom` | `:Policy`, `:MotorPolicy`, `:Claim` | 7 restriction-derived relationships *and* 7 heuristic hierarchy edges |
| Five-level class chain | `:Contract` → … → `:ComprehensiveMotorPolicy` | depth 4 in edges |
| Entities with no relationships | the four `:risk-*` individuals, `:Deductible`, … | drags Coverage, which carries 70% of Connection |
| Datatype properties | `:policyNumber`, `:sumInsured` | must **not** count as object properties |
| Individuals typed by domain classes | `:policy-MOT-0001`, … | admitted to `I`, so they enter `N` |

## Reading the result

- Connection is the weakest metric here, and the report's Observations section
  says why: 21 isolated entities. Most are individuals that are the *target* of
  nothing and the source of nothing. The four `:risk-*` instances are
  referenced by `:coversRisk`, so they count as connected, while leaf vocabulary
  classes like `:Deductible` do not.
- Mean relevance is 0.50 because the z-score sigmoid (B-DEF-05) centres the
  population by construction. Relevance is a *relative* signal within one
  ontology rather than an absolute quality measure. That matters when comparing
  two ontologies of very different size.
- Hierarchical Breadth is 7, not 10, because depth stops at 4 edges and mean
  branching at 2.07. Adding one more subclass level would take depth to 5 and
  the score to 8.

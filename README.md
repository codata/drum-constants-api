# DRUM Constants API

[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](code_of_conduct.md)

**⚠️ EVALUATION PURPOSES ONLY ⚠️**

This is an **experimental edition** of the CODATA DRUM API. It is provided for evaluation and feedback purposes only. Features, endpoints, and data structures are subject to change without notice.

## Overview

The Drum API is a semantic gateway for browsing CODATA fundamental physical constants. Built with FastAPI and backed by an RDF knowledge graph, it provides rich semantic data with full content negotiation and **high-precision serialization**.

The underlying data is sourced from the [CODATA DRUM Constants](https://github.com/codata/drum-constants) repository.

## Try It Now

The API is available for testing at:
**[https://api.codata.org/drum](https://api.codata.org/drum/constants)**

### Interactive Documentation & Tools
- **Knowledge Explorer (Read-Only Viewer)**: `/explorer`
- **Developer Portal & Live Sandbox**: `/`
- **SPARQL Query Console**: `/sparql`
- **Swagger UI**: `/docs`
- **ReDoc**: `/redoc`
- **OWL/RDFS Ontology**: `/ontology`
- **Health & Dataset Metrics**: `/health`

## Features
- **RESTful API** - High-performance engine built with FastAPI (Python 3.12+)
- **Two-Source Precision & IEEE 754 Guidance** - 34-digit IEEE 754 `decimal128` and complete terminating rational expansions (`value`) alongside verbatim NIST strings (`nistValue`), plus `significantDigits`, `fitsFloat32`, `fitsFloat64`, and `recommendedNumericType`
- **Per-Release SI Determination Roles** - `adjustmentRole` (`defining`, `computed_exact`, `adjusted`, `computed_derived`) and `isComputed` on each versioned value across 1998–2022
- **Algebraic Formula Dependency DAG** - Symbolic expressions (`formula`), LaTeX equations (`formulaLatex`), and bidirectional dependency links (`derivedFrom` and `usedIn`)
- **High-Precision RDF** - Custom serializers preserving full decimal and double precision for physical constants
- **Content Negotiation** - HTML, JSON, and RDF formats (Turtle, N-Triples, N3, JSON-LD, RDF/XML, TriG)
- **SPARQL Engine** - Direct access to the RDF knowledge graph via W3C SPARQL 1.1 Protocol (`GET /sparql` and `POST /sparql`)
- **Interactive Explorer & Developer Sandbox** - Built-in read-only viewer (`/explorer`) for scientists and interactive code generator (`/`) for developers

## API Endpoints

### Web & Observability
- `GET /` - Developer Portal, live request sandbox, and code snippet generator (or JSON welcome payload)
- `GET /explorer` - Read-only interactive split-pane viewer for scientists and non-technical users
- `GET /health` - Service health and knowledge graph statistics
- `GET /ontology` - Formal CODATA OWL/RDFS ontology (`codata.ttl`) with content negotiation

### Resource Lists
- `GET /constants` - Browse and filter fundamental constants (`?q=`, `?version=`, `?role=`, `?is_exact=`, `?is_computed=`, `?value_source=`, `?recommended_numeric_type=`, `?quantity=`, `?unit=`, `?include_deprecated=`)
- `GET /quantities` - Browse all physical quantities
- `GET /concepts` - Browse all SKOS taxonomic concepts (including quantities)
- `GET /units` - Browse all units of measurement
- `GET /constants/versions` - Browse all CODATA version releases (1998–2022)

### Resource Details
- `GET /constants/{id}` - Get constant details (by canonical ID or NIST symbol alias such as `h`, `c`, `hbar`), formula DAG links, and values across versions
- `GET /constants/{id}/{versionId}` - Get a specific versioned value and its determination role in that release
- `GET /quantities/{id}` - Get quantity details with associated constants and concepts
- `GET /concepts/{id}` - Get concept details with broader/narrower relationships and definitions
- `GET /units/{id}` - Get unit details with SI Digital Framework and UCUM identifiers
- `GET /constants/versions/{id}` - Get version release information

### Advanced
- `GET /sparql` & `POST /sparql` - Direct W3C SPARQL 1.1 query endpoint (or interactive browser console when opened as `text/html` without `?query=`)

All endpoints support content negotiation via `Accept` header or `?format=` query parameter.

## Quickstart

- Python 3.12 or higher
- [uv](https://docs.astral.sh/uv/) for project management

### Setup and Run

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd drum-api
   ```

2. Create the development environment and install dependencies:
   ```bash
   uv sync
   ```

3. Run the API server:
   ```bash
   uv run uvicorn src.app:app --reload
   ```

4. Visit the API:
   - HTML Browser: http://localhost:8000/
   - API Documentation: http://localhost:8000/docs
   - Browse Constants: http://localhost:8000/constants

5. Run tests:
   ```bash
   uv run pytest
   ```

## API Documentation
When running the API, automatic documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Content Negotiation

All resource detail endpoints support multiple formats via the `Accept` header or `?format=` query parameter:

### Supported Formats

| Format | Accept Header | Query Parameter | Use Case |
|--------|--------------|-----------------|----------|
| HTML | `text/html` | `?format=html` | Human-readable browsing |
| JSON | `application/json` | `?format=json` | API integration (default) |
| JSON-LD | `application/ld+json` | `?format=jsonld` | Linked data / semantic web |
| Turtle | `text/turtle` | `?format=turtle` | RDF serialization |
| RDF/XML | `application/rdf+xml` | `?format=rdfxml` | RDF serialization |
| N-Triples | `application/n-triples` | `?format=ntriples` | RDF serialization |
| N3 | `text/n3` | `?format=n3` | RDF serialization |
| TriG | `application/trig` | `?format=trig` | RDF dataset serialization |

### Examples

Using Accept header:
```bash
# Get speed of light constant as Turtle
curl -H "Accept: text/turtle" http://localhost:8000/constants/SpeedOfLight

# Get Planck constant as JSON-LD
curl -H "Accept: application/ld+json" http://localhost:8000/constants/PlanckConstant
```

Using query parameter:
```bash
# Get speed of light constant as Turtle
curl http://localhost:8000/constants/SpeedOfLight?format=turtle

# Get Planck constant as JSON-LD
curl http://localhost:8000/constants/PlanckConstant?format=jsonld
```

### HTML Format Selector
When viewing resources in HTML format, a format selector in the top-right corner allows switching between all available formats.

## Project Structure
```
drum-api/
├── src/
│   ├── app.py              # FastAPI application with endpoints
│   ├── model.py            # Pydantic data models
│   ├── data/               # RDF data files (.ttl, .rdf)
│   ├── templates/          # Jinja2 HTML templates
│   └── static/             # Static assets (CSS, JS)
├── tests/
│   └── test_fastapi_app.py # API test suite
├── pyproject.toml          # Project configuration and dependencies
├── gunicorn.conf.py        # Gunicorn production configuration
└── README.md
```

## Development

### Running with Uvicorn

The recommended way to run the API during development:

```bash
uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

The `--reload` flag enables auto-reload on code changes.

### Running Tests

```bash
# Run tests with uv
uv run pytest

# Alternatively, run with verbose output
uv run pytest -v
```

## Data Management

### Synchronizing Data

To sync the RDF data with the latest version from the [CODATA DRUM Constants](https://github.com/codata/drum-constants) repository:

```bash
uv run sync-data
```

This will download the latest `codata_constants.ttl` and `codata.ttl` ontology and update `src/data/`.

## Production Deployment

### Using Uvicorn with Workers

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --workers 4
```

### Using Gunicorn + Uvicorn Workers

For high-performance production deployment:

```bash
gunicorn src.app:app --worker-class uvicorn.workers.UvicornWorker --workers 4 --preload --bind 0.0.0.0:8100 --access-logfile - --error-logfile - --log-level info
```

Configuration is provided in `gunicorn.conf.py`.

### Subpath Hosting

The API fully supports deployment under a subpath (e.g., `https://api.example.org/drum-api/`).

**Method 1: Using `--root-path` flag**

```bash
uvicorn src.app:app --root-path /drum-api --host 0.0.0.0 --port 8000
```

Then access at: `http://localhost:8000/drum-api/`

**Method 2: Behind Nginx reverse proxy**

```nginx
location /drum-api/ {
    proxy_pass http://localhost:8000/;
    proxy_set_header X-Forwarded-Prefix /drum-api;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```

**Method 2b: Behind Nginx (Dynamic - defined once)**

```nginx
location ~ ^/(?<prefix>drum-api)(/.*)?$ {
    proxy_pass http://localhost:8000;
    proxy_set_header X-Forwarded-Prefix /$prefix;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```

Run the app normally:
```bash
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Then access at: `https://yourdomain.com/drum-api/`

**Method 3: Behind Apache reverse proxy**

```apache
<Location /drum-api>
    ProxyPass http://localhost:8000/
    ProxyPassReverse http://localhost:8000/
    RequestHeader set X-Forwarded-Prefix /drum-api
</Location>
```

All HTML navigation, API endpoints, and content negotiation work correctly under subpaths.

## Data Sources

This API serves fundamental physical constants from:
- **CODATA** - Committee on Data of the International Science Council
- RDF knowledge graph with semantic relationships
- Constants include values, uncertainties, and version history

## Technology Stack

- **FastAPI** - Modern Python web framework
- **RDFLib** - RDF graph database and SPARQL queries
- **Pydantic** - Data validation and serialization
- **Jinja2** - HTML templating
- **uv** - High-performance Python project management
- **Uvicorn** - ASGI server

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please ensure:
- Tests pass: `uv run pytest`
- Code follows existing patterns
- API changes are documented

## License

Software code is licensed under the [MIT License](LICENSE.txt), while the embedded CODATA RDF knowledge graph and ontology data in `src/data/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSING.md](LICENSING.md) for details.

# SpaceBio-Agent

**AI-powered agentic bioinformatics system for investigating microbial stress-adaptation mechanisms using comparative genomics.**

SpaceBio-Agent is a controlled bioinformatics analysis system designed to inspect, validate, and summarize comparative-genomics datasets through a secure tool-execution architecture and Model Context Protocol (MCP) integration.

## Project Overview

This project is based on the study:

*Draft Genome Sequences of Heat Shock-Tolerant Microbes Isolated from a Spacecraft Assembly Facility.*

- **NCBI BioProject:** PRJNA728748
- **Dataset:** 63 microbial isolates
- **Experimental context:** Isolates survived exposure to 80°C for 15 minutes.
- **Research focus:** Comparative genomic features associated with microbial stress adaptation.

The system integrates multiple genomic feature blocks to support systematic quality control and downstream comparative analysis.

## System Architecture

The system uses a controlled execution pipeline:

```text
GitHub Copilot Agent
        |
        v
MCP Server (MCP v2)
        |
        v
SpaceBio-Agent Tool Adapter
        |
        v
Validated Tool Registry
        |
        v
Secure Execution Runner
        |
        v
Landlock Sandbox
        |
        v
Bioinformatics Analysis Results
```

The MCP adapter exposes a question-investigation endpoint and four direct analysis tools. The direct tools execute through the validated registry and sandboxed runner; the investigator routes supported questions to those tools and packages their evidence.

## MCP Tools

### Investigator and orchestration endpoint

| Tool | Purpose |
|---|---|
| `spacebio_investigate` | Accepts a research question, routes supported requests to one or more direct analysis tools, and returns a validated evidence summary or deterministic report. Unsupported questions return an unsupported response without invoking analysis tools. |

### Direct analysis tools

These endpoints run one specific analysis directly through the secure registered-tool runner.

| Tool | Purpose |
|---|---|
| `spacebio_inspect_matrix` | Inspects the structure and numeric validity of six feature matrices. |
| `spacebio_inspect_feature_qc` | Evaluates feature prevalence, missing values, and identical feature patterns. |
| `spacebio_summarize_pca_loadings` | Validates PCA loading data and summarizes explained variance and feature rankings. |
| `spacebio_validate_panaroo_reduction` | Checks whether the reduced Panaroo matrix accurately represents the original feature patterns. |

### Validated Feature Matrices

The current analysis includes:

- COG
- Integrated
- KEGG
- Modules
- Panaroo
- Stress

Each matrix contains data for 63 isolates.

## Security Architecture

SpaceBio-Agent uses a restricted tool-execution design.

Security controls include:

- Pinned tool-source SHA256 hashes.
- Registry integrity verification.
- Landlock filesystem sandboxing.
- Fixed tool names and allowlisted input paths.
- Restricted filesystem access.
- No arbitrary script or path execution.
- No network access or subprocess execution by analysis tools.
- Execution timeouts and bounded output.

The MCP adapter does not implement arbitrary code execution. It exposes four direct registered tools and an investigator endpoint that can invoke only those tools through the validated runner.

**Environment requirement:** The current sandbox configuration requires Linux Landlock ABI 4 support.

## Repository Structure

```text
SpaceBio-Agent/
├── data/
│   ├── metadata/
│   └── processed/
├── outputs/
│   ├── pca/
│   └── reports/
├── src/
│   ├── agent/
│   └── agent_tools/
│       ├── tools/
│       ├── registry.json
│       ├── runner.py
│       └── mcp_server.py
├── tests/
├── .mcp.json
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/lavenderash-web/SpaceBio-Agent.git
cd SpaceBio-Agent
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## MCP Integration

SpaceBio-Agent supports MCP-based integration with GitHub Copilot.

The workspace configuration is stored in `.mcp.json`.

The server can also be launched manually:

```bash
python -m src.agent_tools.mcp_server
```

For Copilot integration, open the repository in a supported VS Code or GitHub Codespaces environment, discover the `spacebioAgent` MCP server, and start it.

The five MCP endpoints should then be available to the Copilot Agent: the investigator endpoint and four direct analysis tools.

## Testing

Run the complete unit test suite:

```bash
python -m unittest discover -s tests -v
```

The regression suite covers the four direct analysis tools, orchestration, and MCP endpoint registration and dispatch.

## Current Validation Results

The existing real-data validation established:

- Six feature matrices inspected.
- 63 isolates represented in each matrix.
- No missing values in the inspected matrices.
- No duplicate isolate identifiers.
- No invalid numeric values.
- Panaroo reduction validated from 59,762 original features to 623 representative patterns.
- Zero Panaroo pattern mismatches.
- All five PCA feature blocks passed local loading and explained-variance validation.

MCP endpoint registration and dispatch were verified through automated tests. The four registered analysis tools were also independently validated through the secure runner.

## Development Status

**Implemented:**
- Secure tool registry and execution runner.
- Four controlled bioinformatics analysis tools and a research-question investigator endpoint.
- MCP v2 server adapter.
- GitHub Copilot MCP integration.
- Unit testing and real-data validation.

**Future development:**
- Additional comparative-genomics analysis capabilities.
- More advanced statistical and machine-learning workflows.
- Expanded biological interpretation of microbial stress-adaptation patterns.
- Further agent-assisted research workflows.

## License

License information to be added.
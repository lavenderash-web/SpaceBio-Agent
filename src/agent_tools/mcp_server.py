"""MCP v2 adapter for the secure SpaceBio-Agent tool registry."""

import asyncio
from src.agent.orchestrator import investigate
from typing import Any

from mcp.server import MCPServer

from src.agent_tools.runner import run_registered_tool


server = MCPServer(
    name="SpaceBio-Agent",
    version="0.1.0",
    instructions=(
        "Provides a research-question investigator and four controlled "
        "bioinformatics analysis tools. "
        "The analysis tools execute through the validated registry and "
        "Landlock sandbox; investigation routes questions to those tools "
        "and packages their evidence."
    ),
)


@server.tool(
    name="spacebio_inspect_matrix",
    description="Inspect the structure and numeric validity of all six feature matrices.",
)
def inspect_matrix() -> dict[str, Any]:
    return run_registered_tool("spacebio_inspect_matrix")


@server.tool(
    name="spacebio_inspect_feature_qc",
    description="Summarize feature prevalence, missing values and identical feature patterns.",
)
def inspect_feature_qc() -> dict[str, Any]:
    return run_registered_tool("spacebio_inspect_feature_qc")


@server.tool(
    name="spacebio_summarize_pca_loadings",
    description="Validate PCA loadings and summarize explained variance and feature rankings.",
)
def summarize_pca_loadings() -> dict[str, Any]:
    return run_registered_tool("spacebio_summarize_pca_loadings")


@server.tool(
    name="spacebio_validate_panaroo_reduction",
    description="Validate the reduced Panaroo matrix against the original feature patterns.",
)
def validate_panaroo_reduction() -> dict[str, Any]:
    return run_registered_tool("spacebio_validate_panaroo_reduction")

@server.tool(
    name="spacebio_investigate",
    description=(
        "Investigate a bioinformatics research question using "
        "the controlled question router, validated research context, "
        "registered secure tools and scientific evidence packaging. "
        "Unsupported questions are rejected."
    ),
)
def investigate_question(question: str) -> dict[str, Any]:
    return investigate(question)

async def main() -> None:
    await server.run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())

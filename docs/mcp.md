[← Back to README](../README.md)

# MCP server: use the toolkit from an AI assistant

`mcp_server.py` in the repo root is an [MCP](https://modelcontextprotocol.io) (Model Context Protocol) server. MCP is a standard that lets an AI assistant such as Claude call your scripts as tools: you describe what you want in plain words, the assistant picks the tool, fills in the folder and options, runs the script on your machine and reads the result back to you. Nothing is uploaded; the server runs locally (or on your cluster login node).

**Install and connect**

```bash
pip install /path/to/ELECTRA      # provides the `electra-mcp` command
claude mcp add electra -- electra-mcp
```

Other MCP clients: register a server whose command is `electra-mcp`.

| Workflow | Tools |
|---|---|
| OER | `oer_status`, `oer_validate_structure`, `oer_site_report`, `oer_site_ranking`, `oer_volcano_analysis`, `oer_export_table`, `oer_submit_job` |
| HER | `her_validate_structure`, `her_process`, `her_submit_jobs` |
| CORR | `corr_validate_structure`, `corr_process`, `corr_submit_jobs` |

**Safety:** tools that submit SLURM jobs (`*_submit_job(s)`) only do a dry run unless called with `confirm=True`; ask the assistant to confirm with you first. The server has no authentication of its own, so register it only in a client you trust. As with the scripts, no tool creates a POTCAR: add your own to each folder first.

**Example prompts**

- "Validate the CORR structures in `~/work/Cu_site5`."
- "Compute the HER free-energy profiles for Sn_term and A_term in `~/work/her`."
- "Run the CORR analysis in `~/work/Cu_site5` with E(CO2) = -22.96, E(H2) = -6.77, E(H2O) = -14.22 eV."
- "Rank OER sites site_12, site_13 and site_14 at 298 K."
- "Show what would be submitted for CORR in `~/work/Cu_site5` with prefix `cu5`." (then, after checking, "submit them").

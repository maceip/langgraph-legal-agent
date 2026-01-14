# LangGraph Legal Document Agent

A multi-node LangGraph agent for legal document processing and analysis.

## Features

- Document intake and classification
- Legal research node with case law lookup
- Contract analysis with clause extraction
- Risk assessment and compliance checking
- Document generation with templates

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Document       │────▶│   Legal          │────▶│   Risk          │
│  Intake         │     │   Research       │     │   Assessment    │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Document       │◀────│   Contract       │◀────│   Compliance    │
│  Generation     │     │   Analysis       │     │   Check         │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Usage

```python
from legal_agent import create_legal_agent

agent = create_legal_agent()
result = await agent.invoke({
    "document": "path/to/contract.pdf",
    "task": "analyze_liability"
})
```

## Environment Variables

- `OPENAI_API_KEY` - OpenAI API key for LLM
- `PINECONE_API_KEY` - Pinecone for vector search (optional)

## License

MIT

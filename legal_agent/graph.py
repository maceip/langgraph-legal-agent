"""
LangGraph Legal Document Processing Agent

A multi-node workflow for legal document analysis and generation.
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
import operator


class LegalState(TypedDict):
    """State for the legal document workflow."""
    document_content: str
    document_type: str
    extracted_clauses: list[dict]
    legal_research: list[dict]
    risk_assessment: dict
    compliance_issues: list[str]
    generated_document: str
    messages: Annotated[list, operator.add]


def create_llm():
    """Create the LLM instance."""
    return ChatOpenAI(model="gpt-4o", temperature=0)


def document_intake_node(state: LegalState) -> LegalState:
    """Intake and classify the document."""
    llm = create_llm()

    response = llm.invoke([
        HumanMessage(content=f"""Classify this legal document and extract key metadata:

Document: {state['document_content'][:2000]}

Respond with:
1. Document type (contract, agreement, brief, motion, etc.)
2. Parties involved
3. Key dates
4. Subject matter""")
    ])

    return {
        **state,
        "document_type": response.content,
        "messages": [AIMessage(content=f"Document classified: {response.content[:100]}")]
    }


def legal_research_node(state: LegalState) -> LegalState:
    """Perform legal research based on document content."""
    llm = create_llm()

    response = llm.invoke([
        HumanMessage(content=f"""Based on this {state['document_type']}, identify relevant:
1. Applicable laws and regulations
2. Relevant case precedents
3. Industry standards

Document excerpt: {state['document_content'][:1500]}""")
    ])

    research_items = [
        {"type": "research", "content": response.content}
    ]

    return {
        **state,
        "legal_research": research_items,
        "messages": [AIMessage(content="Legal research completed")]
    }


def contract_analysis_node(state: LegalState) -> LegalState:
    """Analyze contract clauses and terms."""
    llm = create_llm()

    response = llm.invoke([
        HumanMessage(content=f"""Extract and analyze key clauses from this document:

{state['document_content'][:3000]}

For each clause, identify:
1. Clause type (liability, indemnification, termination, etc.)
2. Key terms and conditions
3. Potential issues or ambiguities""")
    ])

    clauses = [
        {"analysis": response.content}
    ]

    return {
        **state,
        "extracted_clauses": clauses,
        "messages": [AIMessage(content="Contract analysis completed")]
    }


def risk_assessment_node(state: LegalState) -> LegalState:
    """Assess risks based on clauses and research."""
    llm = create_llm()

    clauses_summary = str(state.get('extracted_clauses', []))
    research_summary = str(state.get('legal_research', []))

    response = llm.invoke([
        HumanMessage(content=f"""Based on the extracted clauses and legal research, assess risks:

Clauses: {clauses_summary[:1000]}
Research: {research_summary[:1000]}

Provide:
1. Risk level (Low/Medium/High)
2. Key risk areas
3. Mitigation recommendations""")
    ])

    return {
        **state,
        "risk_assessment": {"analysis": response.content},
        "messages": [AIMessage(content="Risk assessment completed")]
    }


def compliance_check_node(state: LegalState) -> LegalState:
    """Check document for compliance issues."""
    llm = create_llm()

    response = llm.invoke([
        HumanMessage(content=f"""Review this document for compliance with:
1. GDPR (if applicable)
2. Industry regulations
3. Standard legal requirements

Document type: {state['document_type']}
Risk assessment: {state.get('risk_assessment', {})}

List any compliance issues found.""")
    ])

    issues = response.content.split('\n') if response.content else []

    return {
        **state,
        "compliance_issues": issues,
        "messages": [AIMessage(content=f"Compliance check found {len(issues)} potential issues")]
    }


def document_generation_node(state: LegalState) -> LegalState:
    """Generate summary or revised document."""
    llm = create_llm()

    response = llm.invoke([
        HumanMessage(content=f"""Generate a comprehensive summary report for this legal document:

Document Type: {state['document_type']}
Key Clauses: {str(state.get('extracted_clauses', []))[:500]}
Risk Assessment: {str(state.get('risk_assessment', {}))}
Compliance Issues: {state.get('compliance_issues', [])}

Create a structured summary suitable for legal review.""")
    ])

    return {
        **state,
        "generated_document": response.content,
        "messages": [AIMessage(content="Document generation completed")]
    }


def should_continue(state: LegalState) -> Literal["risk_assessment", "compliance_check", END]:
    """Determine next step based on document type."""
    doc_type = state.get('document_type', '').lower()

    if 'contract' in doc_type or 'agreement' in doc_type:
        return "risk_assessment"
    return "compliance_check"


def create_legal_agent():
    """Create the legal document processing agent."""

    # Build the graph
    workflow = StateGraph(LegalState)

    # Add nodes
    workflow.add_node("document_intake", document_intake_node)
    workflow.add_node("legal_research", legal_research_node)
    workflow.add_node("contract_analysis", contract_analysis_node)
    workflow.add_node("risk_assessment", risk_assessment_node)
    workflow.add_node("compliance_check", compliance_check_node)
    workflow.add_node("document_generation", document_generation_node)

    # Define edges
    workflow.set_entry_point("document_intake")
    workflow.add_edge("document_intake", "legal_research")
    workflow.add_edge("legal_research", "contract_analysis")
    workflow.add_conditional_edges(
        "contract_analysis",
        should_continue,
        {
            "risk_assessment": "risk_assessment",
            "compliance_check": "compliance_check"
        }
    )
    workflow.add_edge("risk_assessment", "compliance_check")
    workflow.add_edge("compliance_check", "document_generation")
    workflow.add_edge("document_generation", END)

    # Compile with memory
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


async def process_document(document_path: str, task: str = "full_analysis"):
    """Process a legal document through the workflow."""

    # Read document content
    with open(document_path, 'r') as f:
        content = f.read()

    agent = create_legal_agent()

    config = {"configurable": {"thread_id": "legal-doc-1"}}

    result = await agent.ainvoke(
        {
            "document_content": content,
            "document_type": "",
            "extracted_clauses": [],
            "legal_research": [],
            "risk_assessment": {},
            "compliance_issues": [],
            "generated_document": "",
            "messages": []
        },
        config=config
    )

    return result


if __name__ == "__main__":
    import asyncio

    # Example usage
    sample_doc = """
    SERVICE AGREEMENT

    This Service Agreement ("Agreement") is entered into as of January 1, 2024
    between Acme Corporation ("Provider") and Beta Inc. ("Client").

    1. SERVICES
    Provider agrees to provide software development services as outlined in
    Exhibit A attached hereto.

    2. PAYMENT
    Client shall pay Provider $10,000 per month for services rendered.

    3. LIMITATION OF LIABILITY
    Provider's total liability shall not exceed the total fees paid under
    this Agreement in the preceding 12 months.

    4. TERM
    This Agreement shall commence on the Effective Date and continue for
    one (1) year unless terminated earlier.
    """

    # Write sample and process
    with open("/tmp/sample_contract.txt", "w") as f:
        f.write(sample_doc)

    result = asyncio.run(process_document("/tmp/sample_contract.txt"))
    print("Generated Document:")
    print(result.get("generated_document", "No output"))

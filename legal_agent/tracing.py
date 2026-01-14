"""OpenTelemetry tracing configuration for the Legal Agent."""

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME
from opentelemetry.instrumentation.langchain import LangchainInstrumentor
import os


def setup_tracing(
    service_name: str = "langgraph-legal-agent",
    endpoint: str = None
):
    """
    Initialize OpenTelemetry tracing for the legal agent.

    Args:
        service_name: Name of the service for tracing
        endpoint: OTLP endpoint (defaults to env var OTEL_EXPORTER_OTLP_ENDPOINT)
    """
    endpoint = endpoint or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "http://localhost:4317"
    )

    # Create resource with service name
    resource = Resource.create({
        SERVICE_NAME: service_name,
        "service.version": "1.0.0",
        "deployment.environment": os.getenv("ENVIRONMENT", "development")
    })

    # Create tracer provider
    provider = TracerProvider(resource=resource)

    # Configure OTLP exporter
    otlp_exporter = OTLPSpanExporter(
        endpoint=endpoint,
        insecure=True  # Set to False in production with TLS
    )

    # Add batch processor for efficient export
    provider.add_span_processor(
        BatchSpanProcessor(otlp_exporter)
    )

    # Set the global tracer provider
    trace.set_tracer_provider(provider)

    # Instrument LangChain
    LangchainInstrumentor().instrument()

    return trace.get_tracer(service_name)


def get_tracer(name: str = "langgraph-legal-agent"):
    """Get a tracer instance."""
    return trace.get_tracer(name)


# Custom span decorator for workflow nodes
def trace_node(node_name: str):
    """Decorator to trace workflow nodes."""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            tracer = get_tracer()
            with tracer.start_as_current_span(
                f"node.{node_name}",
                attributes={
                    "node.name": node_name,
                    "node.type": "langgraph_node"
                }
            ) as span:
                try:
                    result = await func(*args, **kwargs)
                    span.set_attribute("node.success", True)
                    return result
                except Exception as e:
                    span.set_attribute("node.success", False)
                    span.set_attribute("node.error", str(e))
                    raise
        return wrapper
    return decorator

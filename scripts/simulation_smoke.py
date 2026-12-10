"""Run the live Gemini committee on the original fictional scenario."""
import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.research.llm import GeminiProvider
from app.simulation import Simulation, EVENTS
from app.schemas import ShockEventRequest


async def main():
    provider = GeminiProvider(Settings.from_env())
    try:
        scenario = Simulation(provider)
        result = await scenario.run("SIMLOOM")
        report = result["research"]
        print("fixture=fictional", "forecast="+result["forecast"].status.value,
              "portfolio="+result["portfolio"].status.value, "committee="+report.status.value,
              "calls=", report.telemetry.request_count, "rebuttals=", len(report.rebuttals),
              "judge=", bool(report.thesis), "audit=", report.citation_audit_complete,
              "agent_errors=", [agent.error_code for agent in report.agents])
        if report.status.value != "complete":
            return 1
        for label, text in EVENTS.items():
            response = await scenario.shocks.submit(report.analysis_id, ShockEventRequest(ticker="SIMLOOM", text=text))
            print(label, response.classification.classification.value, "revised_committee=", response.revised_analysis.status.value if response.revised_analysis else None)
        return 0
    finally:
        await provider.aclose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))


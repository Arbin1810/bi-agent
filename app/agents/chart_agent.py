from app.agents.base_agent import BaseAgent
from app.tenancy import current_tenant_id, registry
from app.visualization.charts import generate_charts


class ChartAgent(BaseAgent):
    name = "ChartAgent"

    def run(self, state: dict) -> dict:
        self.log("Generating charts")
        df = state.get("data")
        if df is None or df.empty:
            state["charts"] = []
            return state

        # Phase B2: charts are tenant-scoped. Under the default tenant,
        # registry.charts_dir("default") == settings.charts_dir, so
        # legacy behavior is unchanged.
        out_dir = registry.charts_dir(current_tenant_id())
        charts = generate_charts(df, question=state["question"], output_dir=out_dir)
        state["charts"] = charts
        return state
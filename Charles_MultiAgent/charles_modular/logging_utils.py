"""Logging helpers for agent I/O and run summaries."""

from datetime import datetime


class SimpleLogger:
    def __init__(self):
        self.logs = []
        self.processing_printed = False

    def log_agent_io(self, agent_name: str, input_data: str, output_data: str, stage: str = ""):
        log_entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "agent": agent_name,
            "stage": stage,
            "input": input_data,
            "output": output_data,
        }
        self.logs.append(log_entry)
        if input_data and output_data:
            print(f"\n{agent_name.upper()} {stage}")
            print(f"QUESTION: {input_data}")
            print(f"\nRESPONSE: {output_data}")
            print("=" * 40)

    def log_critique_reasoning(self, reasoning: str, validation_result: str):
        log_entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "agent": "CRITIQUE",
            "stage": "FACT_CHECK",
            "reasoning": reasoning,
            "result": validation_result,
        }
        self.logs.append(log_entry)
        print(f"\n🔍 CRITIQUE FACT-CHECK")
        print(f"REASONING:\n{reasoning}")
        print(f"RESULT: {validation_result}")
        print("=" * 40)

    def log_final_summary(self, result: dict):
        text_lines = []
        text_lines.append("🏁 FINAL SUMMARY")
        text_lines.append("=" * 80)
        text_lines.append(f"Question: {result.get('user_question')}")
        text_lines.append(f"Total Iterations: {result.get('iteration_count')}")
        text_lines.append(f"Per-Agent Iterations: {result.get('agent_iteration_counts')}")
        text_lines.append(f"Agents Consulted: {list(result.get('responses', {}).keys())}")
        if result.get("critique_status"):
            validation = result["critique_status"].get("overall_validation")
            text_lines.append(f"Final Validation: {validation}")
        if result.get("final_answer"):
            text_lines.append("")
            text_lines.append("FINAL ANSWER (Synthesized):")
            text_lines.append(result["final_answer"])
        text = "\n".join(text_lines)
        self.logs.append(
            {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "agent": "SYSTEM",
                "stage": "FINAL_SUMMARY",
                "text": text,
            }
        )

    def save_txt(self, filepath="run_logs.txt"):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("📜 COMPLETE LOG DUMP\n")
            f.write("=" * 80 + "\n")
            for i, entry in enumerate(self.logs, 1):
                ts = entry.get("timestamp", "")
                agent = entry.get("agent", "?")
                stage = entry.get("stage", "")
                f.write(f"[{i}] {ts} | {agent} | {stage}\n")
                for k in ("input", "output", "reasoning", "result", "text"):
                    if entry.get(k):
                        f.write(f"\n{k.upper()}:\n{entry[k]}\n")
                f.write("-" * 80 + "\n")


logger = SimpleLogger()

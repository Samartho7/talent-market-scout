import json
import os
import uuid
from langgraph.types import Command
from app.graph.workflow import build_graph


def run_and_save_sample(request_text: str, sample_prefix: str):
    print("\n" + "=" * 65)
    print(f"RUNNING SCENARIO: {request_text}")
    print("=" * 65)

    app = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    state = app.invoke({"raw_request": request_text}, config=config)

    while state.get("__interrupt__"):
        payload = state["__interrupt__"][0].value
        pause_type = payload.get("pause_type")

        if pause_type == "clarification":
            print("\n[PAUSE #1 - CLARIFICATION NEEDED]")
            print(payload["message"])
            answers = {}
            for idx, question in enumerate(payload["questions"], start=1):
                ans = input(f"  Q{idx}: {question}\n  Your answer: ").strip()
                answers[question] = ans
            state = app.invoke(Command(resume=answers), config=config)

        elif pause_type == "plan_approval":
            plan = payload["proposed_plan"]
            print("\n[PAUSE #2 - APPROVE OR EDIT SEARCH PLAN]")
            print(f"  Queries     : {plan['queries']}")
            print(f"  Location    : {plan['location']}")
            print(f"  Lookback    : {plan['max_days_old']} days")
            choice = input("  Press Enter to approve, or type 'edit' to customize: ").strip().lower()

            if choice == "edit":
                raw_q = input("  New queries (comma-separated, or blank to keep): ").strip()
                new_loc = input("  New location (or blank to keep): ").strip()
                new_days = input("  New lookback days (30/60/90, or blank to keep): ").strip()

                edits = {}
                if raw_q:
                    edits["queries"] = [q.strip() for q in raw_q.split(",") if q.strip()]
                if new_loc:
                    edits["location"] = new_loc
                if new_days.isdigit():
                    edits["max_days_old"] = int(new_days)

                state = app.invoke(Command(resume=edits), config=config)
            else:
                state = app.invoke(Command(resume={"approved": True}), config=config)

    os.makedirs("samples", exist_ok=True)
    json_path = os.path.join("samples", f"{sample_prefix}.json")
    md_path = os.path.join("samples", f"{sample_prefix}.md")

    sample_payload = {
        "raw_request": request_text,
        "clarification_questions": state.get("clarification_questions", []),
        "clarification_answers": state.get("clarification_answers", {}),
        "final_search_plan": state.get("search_plan", {}),
        "market_brief": state["final_brief_json"],
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sample_payload, f, indent=2, ensure_ascii=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(state["final_brief_md"])

    print("\n" + state["final_brief_md"])
    print(f"\nSaved sample outputs -> {json_path} and {md_path}")


if __name__ == "__main__":
    run_and_save_sample(
        "Mid-level Data Analyst in Bangalore, Hybrid",
        "clear_request_data_analyst_bangalore",
    )
    run_and_save_sample(
        "Engineer, Texas",
        "ambiguous_request_engineer_texas",
    )
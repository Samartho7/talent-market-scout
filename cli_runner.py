import uuid
from langgraph.types import Command
from app.graph.workflow import build_graph


def run_interactive(request_text: str):
    print("\n" + "=" * 65)
    print(f"NEW RUN | REQUEST: {request_text}")
    print("=" * 65)

    app = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # Initial invocation
    state = app.invoke({"raw_request": request_text}, config=config)

    # Loop while the graph is paused at an interrupt()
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

    print("\n[RUN COMPLETE]")
    print(f"Final Role: {state['role']} | Location: {state['location']} ({state['country_code']})")
    print(f"Retries Used: {state['retry_count']} | Raw Postings Collected: {len(state['postings'])}")
    print("Run Notes:")
    for note in state["run_notes"]:
        print(f"  - {note}")


if __name__ == "__main__":
    # Test 1: Clear request (skips Pause #1, triggers Pause #2 plan approval)
    run_interactive("Mid-level Data Analyst in Bangalore")

    # Test 2: Ambiguous request (triggers Pause #1 clarification AND Pause #2 plan approval)
    run_interactive("Engineer in Texas")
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

    analysis = state.get("analysis", {})
    demand = analysis.get("demand", {})
    comp = analysis.get("compensation", {})
    skills = analysis.get("skills", {})

    print("\n[MARKET ANALYSIS SUMMARY]")
    print(f"Unique Postings   : {analysis.get('unique_postings_count')} (removed {analysis.get('duplicates_removed')} duplicates)")
    print(f"Relevant Postings : {skills.get('relevant_postings_count')} | Confidence: {analysis.get('overall_confidence')}")
    print(f"Recent (7d / 30d) : {demand.get('posted_last_7_days')} / {demand.get('posted_last_30_days')}")
    print(f"Top Employers     : {demand.get('top_employers')}")
    print(f"Salary Disclosed  : {comp.get('disclosed_count')}/{analysis.get('unique_postings_count')} ({comp.get('disclosure_rate_pct')}%)")
    print(f"Median Salary     : {comp.get('formatted_median')}")
    print(f"Middle 50% (IQR)  : {comp.get('formatted_middle_50')}")
    print("Top Skills        :")
    for s in skills.get("top_skills", [])[:7]:
        print(f"  - {s['skill']}: {s['posting_count']} postings ({s['share_pct']}%)")


if __name__ == "__main__":
    # Test 1: Clear request (skips Pause #1, triggers Pause #2 plan approval)
    run_interactive("Mid-level Data Analyst in Bangalore")

    # Test 2: Ambiguous request (triggers Pause #1 clarification AND Pause #2 plan approval)
    run_interactive("Engineer in Texas")
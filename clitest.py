"""
cli_test.py
-----------
Runs the RAG backend directly from the command line, with no Streamlit,
no browser, no web server involved at all. This isolates whether issues
are in the RAG logic itself (rag_chain.py / policy_router.py) versus
something in how Streamlit serves the app.

Run:
    python cli_test.py
"""

from rag_chain import get_answer, get_known_policies

def main():
    print("=" * 60)
    print("Coforge HR Policy Assistant — CLI test mode")
    print("=" * 60)

    print("\nLoading known policies from the vector store...")
    known_policies = get_known_policies()

    if not known_policies:
        print("\n⚠️  No policies found in the vector store.")
        print("Run 'python ingest.py' first, then try this again.")
        return

    print(f"\nIndexed policies ({len(known_policies)}):")
    for name in known_policies:
        print(f"  - {name}")

    chat_history = []

    print("\nType your question and press Enter.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        if not user_input:
            continue

        print("Assistant is thinking...")

        try:
            answer, detected_policy = get_answer(user_input, chat_history)
        except Exception as e:
            print(f"\n❌ ERROR while generating answer:")
            print(f"   {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            continue

        print(f"\nAssistant: {answer}")
        if detected_policy:
            print(f"[Answered from: {detected_policy}]")
        print()

        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
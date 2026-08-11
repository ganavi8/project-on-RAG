from services.conversation_memory import ConversationMemory


def main():

    print("=" * 70)
    print("LEVEL 3 - TASK 1")
    print("CONVERSATIONAL MEMORY TEST")
    print("=" * 70)

    memory = ConversationMemory(max_turns=5)

    # First conversation
    memory.add_turn(
        "What is Ganavi's CGPA?",
        "Ganavi's CGPA is 9.0 / 10."
    )

    # Second conversation
    memory.add_turn(
        "What is her college?",
        "Ganavi studied at Kalpataru Institute of Technology, Tiptur, Karnataka."
    )

    # Third conversation
    memory.add_turn(
        "What is her branch?",
        "Ganavi's branch is Artificial Intelligence & Machine Learning."
    )

    print("\nConversation History:")
    print("-" * 70)

    print(memory.get_context())

    print("\n" + "=" * 70)
    print("MEMORY CHECK")
    print("=" * 70)

    context = memory.get_context()

    checks = [
        "Ganavi's CGPA is 9.0 / 10." in context,
        "Kalpataru Institute of Technology" in context,
        "Artificial Intelligence & Machine Learning" in context
    ]

    for i, result in enumerate(checks, 1):

        if result:
            print(f"Check {i}: PASS")
        else:
            print(f"Check {i}: FAIL")

    if all(checks):
        print("\nRESULT: PASS")
        print("Conversational memory is working correctly.")
    else:
        print("\nRESULT: FAIL")


if __name__ == "__main__":
    main()
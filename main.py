
from rag import (
    generate_answer,
    conversation_history,
    clear_saved_history,
    list_documents,
    get_database_stats
)


def print_header():
    print("\n")
    print("=" * 60)
    print("                 AI BANKING ASSISTANT")
    print("                 Powered by RAG + Ollama")
    print("=" * 60)
    print("\nWelcome! Ask me any banking-related question.")
    print("Type /help to see available commands.")
    print("-" * 60)


def show_help():
    print("\nAVAILABLE COMMANDS")
    print("-" * 40)
    print("/help       - Show available commands")
    print("/documents  - View indexed documents")
    print("/add        - Instructions to add documents")
    print("/stats      - View database statistics")
    print("/history    - View saved conversation history")
    print("/clear      - Clear conversation history")
    print("/exit       - Close the assistant")
    print("-" * 40)


def show_documents():
    documents = list_documents()

    print("\nINDEXED DOCUMENTS")
    print("-" * 40)

    if not documents:
        print("No documents found.")
        return

    for index, document in enumerate(documents, start=1):
        print(f"{index}. {document['source']} - {document['chunks']} chunks")

    print("-" * 40)


def show_add_instructions():
    print("\nADD NEW DOCUMENTS")
    print("-" * 40)
    print("1. Open the banking_docs folder.")
    print("2. Copy your PDF or TXT banking document into it.")
    print("3. Save the document.")
    print("4. Open the VS Code terminal.")
    print("5. Run: python ingest.py")
    print("6. Restart the assistant if it is already running.")
    print("-" * 40)


def show_stats():
    stats = get_database_stats()

    print("\nDATABASE STATISTICS")
    print("-" * 40)

    for key, value in stats.items():
        print(f"{key}: {value}")

    print("-" * 40)


def show_history():
    print("\nSAVED CONVERSATION HISTORY")
    print("-" * 40)

    if not conversation_history:
        print("No saved conversation history.")
        return

    for index, turn in enumerate(conversation_history, start=1):
        print(f"\nConversation {index}")
        print(f"You: {turn['question']}")
        print(f"Assistant: {turn['answer']}")

    print("-" * 40)


def main():
    print_header()

    print(f"\nLoaded {len(conversation_history)} saved conversation turns.")

    while True:
        try:
            question = input("\nYou: ").strip()

            if not question:
                continue

            command = question.lower()

            if command == "/help":
                show_help()

            elif command == "/documents":
                show_documents()

            elif command == "/add":
                show_add_instructions()

            elif command == "/stats":
                show_stats()

            elif command == "/history":
                show_history()

            elif command == "/clear":
                clear_saved_history()
                print("\nConversation history cleared successfully.")

            elif command == "/exit":
                print("\nThank you for using AI Banking Assistant.")
                print("Goodbye!")
                break

            elif command.startswith("/"):
                print("\nUnknown command. Type /help to see available commands.")

            else:
                print("\nAssistant is thinking...\n")

                answer, sources = generate_answer(question)

                print("Assistant:")
                print(answer)

                if sources:
                    print("\nSources:")
                    for source in sources:
                        print(f"- {source}")

                print("\n" + "-" * 60)

        except KeyboardInterrupt:
            print("\n\nAssistant closed.")
            break

        except Exception as error:
            print(f"\nAn error occurred: {error}")


if __name__ == "__main__":
    main()

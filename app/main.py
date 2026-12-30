def main():
    print("=" * 50)
    print("AI School Intelligence Assistant")
    print("=" * 50)

    question = input("\nAsk a question about your school: ").strip()

    if not question:
        print("Please enter a valid question.")
        return

    print(f"\nQuestion received: {question}")
    print("Status: Ready for AI processing.")


if __name__ == "__main__":
    main()
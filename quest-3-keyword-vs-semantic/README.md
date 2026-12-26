3 Queries Where Keyword vs. Meaning Search Differ
1. Query: "How do I stop hackers from breaking into my account?"
Keyword Search (TF-IDF): Struggles because the words "hackers" and "breaking into" do not appear in the 50 documents.

Embedding / Meaning Search (all-MiniLM-L6-v2):

[Score: 0.366] All workspace data is encrypted in transit using TLS and at rest with AES-256.

[Score: 0.341] Use artificial intelligence inside your workspace to automate writing tasks.

Why they differ: Semantic search captures the security intent behind "hackers" and "breaking into" and matches it to the encryption (TLS / AES-256) document, even though there is zero exact keyword overlap.

2. Query: "I want to save money on a subscription as a university learner."
Keyword Search (TF-IDF): Matches generic terms like "subscription" or "billing" and misses the student discount document.

Embedding / Meaning Search (all-MiniLM-L6-v2):

Recognizes that "university learner" ≈ "students and teachers" and "save money" ≈ "for free", surfacing the Educational accounts for students and teachers receive Plus features for free document.

Why they differ: Keyword search relies on exact word matches, while embedding search understands synonyms and intent (university learner → student).

3. Query: "How can I connect my team's chat app to my workspace?"
Keyword Search (TF-IDF): Looks literally for "connect", "team", or "workspace", which appear in many unrelated docs.

Embedding / Meaning Search (all-MiniLM-L6-v2):

Connects the concept of "chat app" to Slack, ranking the Connect Slack, GitHub, and Jira to pull live link previews into docs document at the top.

Why they differ: The word "Slack" is never in the query, so keyword search misses the specific integration, whereas embedding search knows Slack is a team chat app.

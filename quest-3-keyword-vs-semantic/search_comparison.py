import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. 50 dokumente (përshkrime produktesh & FAQ për Notion)
documents = [
    # AI & Writing (1-10)
    "Notion AI helps you draft, edit, and summarize meeting notes automatically.",
    "Use artificial intelligence inside your workspace to automate writing tasks.",
    "Translate pages into multiple languages with one click using Notion AI.",
    "Generate action items and key takeaways from long documents instantly.",
    "Improve grammar, tone, and clarity across your team docs.",
    "Ask Q&A across your entire workspace to find answers from past notes.",
    "Brainstorm blog post ideas and outlines directly inside a blank page.",
    "Summarize lengthy PDFs and research articles into short bullet points.",
    "Auto-fill database properties with summaries and extracted keywords.",
    "Draft professional emails and project updates faster with AI prompts.",
    # Wiki & Knowledge Management (11-20)
    "Build a company wiki to organize team knowledge in one shared space.",
    "Centralize all internal documentation, policies, and SOPs.",
    "Create verified pages so employees always trust the latest information.",
    "Organize onboarding guides for new hires with nested subpages.",
    "Use breadcrumb navigation and sidebar trees to structure documentation.",
    "Set page ownership and expiration reminders for outdated wiki articles.",
    "Track who viewed or edited important internal handbooks.",
    "Link related docs together with @mentions and backlinks.",
    "Archive old project specs without losing searchable history.",
    "Share read-only handbooks publicly on the web with custom domains.",
    # Databases & Projects (21-30)
    "Manage sprints, roadmaps, and tasks using relational databases.",
    "Switch between Kanban board, calendar, timeline, and table views.",
    "Automate task status changes and Slack notifications with workflows.",
    "Connect project tasks directly to design specs and meeting notes.",
    "Filter and sort bug trackers by priority, assignee, and due date.",
    "Use templates to standardize weekly standups and retrospectives.",
    "Calculate project completion percentages using database rollups.",
    "Create custom formulas to track deadlines and overdue deliverables.",
    "Assign tasks to teammates and trigger instant inbox reminders.",
    "Visualize quarterly goals and OKRs linked to daily execution.",
    # Security, Pricing & Admin (31-40)
    "Free plan includes unlimited pages and blocks for individual users.",
    "Plus plan adds unlimited file uploads and 30-day page history.",
    "Business plan includes SAML SSO, bulk PDF export, and private teamspaces.",
    "Enterprise plan offers audit logs, SCIM provisioning, and dedicated support.",
    "All workspace data is encrypted in transit using TLS and at rest with AES-256.",
    "Admins can control guest permissions and restrict public page sharing.",
    "Two-factor authentication protects user accounts from unauthorized login.",
    "Compliance certifications include SOC 2 Type II, ISO 27001, and GDPR.",
    "Billing can be switched between monthly and annual subscriptions.",
    "Educational accounts for students and teachers receive Plus features for free.",
    # Integrations & Mobile / Offline (41-50)
    "Sync your Notion calendar with Google Calendar to manage meetings.",
    "Connect Slack, GitHub, and Jira to pull live link previews into docs.",
    "Embed Figma prototypes, Loom videos, and Google Sheets directly on a page.",
    "Use the Notion API to build custom automations and internal tools.",
    "Capture web articles and bookmarks using the Notion Web Clipper extension.",
    "Access notes on iOS and Android apps with quick capture widgets.",
    "Import existing files from Markdown, Word, Google Docs, and Confluence.",
    "Export workspace pages as Markdown, CSV, or clean PDF documents.",
    "Customize workspace icons, cover images, and fonts for personal style.",
    "Collaborate in real time with comments, reactions, and live cursors.",
]

# 2. Përgatit Keyword Search (TF-IDF)
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(documents)

# 3. Përgatit Embedding / Meaning Search
model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = model.encode(documents)

# 4. 3 pyetje ku Keyword dhe Embedding search dallojnë qartë
queries = [
    "How do I stop hackers from breaking into my account?",
    "I want to save money on a subscription as a university learner.",
    "How can I connect my team's chat app to my workspace?",
]

for q in queries:
    print("=" * 75)
    print(f"QUERY: {q}\n")

    # Keyword Search
    q_tfidf = tfidf.transform([q])
    kw_scores = cosine_similarity(q_tfidf, tfidf_matrix)[0]
    kw_top = np.argsort(kw_scores)[::-1][:2]

    print("KEYWORD SEARCH (TF-IDF):")
    for idx in kw_top:
        print(f"  [Score: {kw_scores[idx]:.3f}] {documents[idx]}")

    # Meaning / Embedding Search
    q_emb = model.encode([q])
    emb_scores = cosine_similarity(q_emb, doc_embeddings)[0]
    emb_top = np.argsort(emb_scores)[::-1][:2]

    print("\nEMBEDDING / MEANING SEARCH (all-MiniLM-L6-v2):")
    for idx in emb_top:
        print(f"  [Score: {emb_scores[idx]:.3f}] {documents[idx]}")
    print()
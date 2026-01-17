# Query Guide for Email RAG System

## What Kinds of Questions Work Best?

The RAG system works best with questions that match the content and language used in the emails. Here are some guidelines:

### ✅ Good Query Types

1. **Topic-based queries** (most effective):
   - "What training opportunities are mentioned?"
   - "Tell me about budget approvals"
   - "What are the team announcements?"
   - "Emails about professional development"


2. **Subject/content queries**:
   - "What emails discuss project updates?"
   - "Tell me about meeting requests"
   - "Information about technical issues"

3. **Action-based queries**:
   - "Who requested budget approval?"
   - "What deadlines were extended?"
   - "What vendor proposals were made?"

### ❌ Less Effective Query Types

1. **Very specific details** that might not be in the dataset:
   - "What is Caleb's phone number?" (if not in emails)
   - "What was the exact budget amount?" (might be in email but chunked)

2. **Questions requiring reasoning across many emails**:
   - "What is the trend in project delays?" (requires aggregation)

3. **Questions with unusual terminology** not used in emails:
   - "What are the KPIs?" (if emails don't use this term)

## Tips for Better Results

1. **Use natural language** - The system uses semantic search, so use phrases similar to how they appear in emails
2. **Be specific but not too narrow** - "training" works better than "learning opportunities for skill enhancement"
3. **Try synonyms** - If "professional development" doesn't work, try "training" or "workshop"
4. **Use email-specific terms** - Reference subjects, senders, or topics you know are in the emails

## Example Queries That Should Work

Based on the email dataset structure, these should work well:

- "training opportunities"
- "budget approval requests"
- "team announcements"
- "meeting requests"
- "project updates"
- "Kate Hughes emails"
- "deadline extensions"
- "vendor proposals"
- "performance reviews"
- "client feedback"

## Troubleshooting

If you're getting "No relevant chunks found":

1. **Check index statistics** - The system will show how many chunks are indexed
2. **Try more general queries** - Instead of "Caleb appointment", try "Caleb" or "appointments"
3. **Use keywords from email subjects** - Check what subjects exist in the dataset
4. **Rebuild the index** - Delete `email_index.index` and `email_index.chunks` files and rerun

## Understanding Similarity Scores

- **Scores close to 1.0**: Very similar content
- **Scores 0.5-0.8**: Moderately relevant
- **Scores 0.0-0.5**: Somewhat relevant
- **Negative scores**: Dissimilar (but still returned if above threshold)

The system returns all results from FAISS, so even low scores are shown. This helps you see what the system is finding.

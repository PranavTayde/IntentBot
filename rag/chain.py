"""Question classification and grounded answers from the loan knowledge base."""

import logging
import re

from openai import AsyncAzureOpenAI

from rag.retriever import retrieve_context

NO_SUPPORTED_ANSWER = "NO_SUPPORTED_ANSWER"
logger = logging.getLogger(__name__)

async def classify_customer_message(
    client: AsyncAzureOpenAI,
    deployment: str,
    message: str,
) -> tuple[str, str | None]:

    result = await client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": """
Classify the customer's latest message into exactly one category.

1. CONVERSATION:
Greetings, thanks, yes/no, interest or disinterest,
callback requests, and call endings.

2. PERSONAL_LOAN_QUERY:
Questions specifically asking for general information
about personal loans, such as:
- Meaning or definition of a personal loan
- Purpose and features of personal loans
- General loan process
- Documents required
- Loan terminology and concepts

Return:
PERSONAL_LOAN_QUERY: followed by a concise English
translation of the question.

3. OTHER_QUERY:
Questions about interest rates, eligibility, approval,
credit score, loan offers, customer-specific financial
details, or topics unrelated to general personal-loan
information.

Return exactly OTHER_QUERY.

Do not answer the customer's question.
If unsure whether it is a general personal-loan question
or a restricted financial question, return OTHER_QUERY.
"""
            },
            {"role": "user", "content": message},
        ],
        temperature=0,
        max_completion_tokens=100,
        reasoning_effort="none",
    )

    classification = (result.choices[0].message.content or "").strip()
    category_matches = list(
        re.finditer(
            r"\b(PERSONAL_LOAN_QUERY|OTHER_QUERY|CONVERSATION)\b",
            classification,
            flags=re.IGNORECASE,
        )
    )

    if category_matches:
        categories = {match.group(1).upper() for match in category_matches}
        if len(categories) == 1:
            category = categories.pop()
            if category != "PERSONAL_LOAN_QUERY":
                return category, None

            match = category_matches[0]
            search_query = classification[match.end():].strip()
            search_query = re.sub(
                r"^(?:translation|search query|question)\s*[:=-]\s*",
                "",
                search_query,
                flags=re.IGNORECASE,
            ).strip(" \t\r\n:=-\"'")
            return "PERSONAL_LOAN_QUERY", search_query or message

        logger.warning(
            "Customer message classifier returned conflicting categories; "
            "treating it as OTHER_QUERY"
        )
        return "OTHER_QUERY", None

    legacy_question = re.match(
        r"^(?:QUESTION|TRANSLATION)\s*[:=-]\s*(.+)$",
        classification,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if legacy_question:
        return "PERSONAL_LOAN_QUERY", legacy_question.group(1).strip()

    logger.warning(
        "Customer message classifier returned an unrecognized category; "
        "treating it as OTHER_QUERY"
    )
    return "OTHER_QUERY", None



async def answer_question(
    client: AsyncAzureOpenAI,
    deployment: str,
    question: str,
    search_query: str,
) -> str | None:
    """Answer only when the retrieved knowledge-base context supports an answer."""
    results = retrieve_context(search_query, top_k=3)
    if not results or results[0]["score"] <= 0:
        return None

    context = "\n\n".join(result["text"] for result in results)
    result = await client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a personal-loan information assistant. Answer the "
                    "customer's question using only facts explicitly stated in the "
                    "retrieved context. If the context does not contain enough "
                    "information to answer, return exactly "
                    f"{NO_SUPPORTED_ANSWER}. Never infer rates, approval, eligibility "
                    "or other facts. Answer briefly in the same language as the "
                    "customer. Do not use markdown."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Retrieved knowledge-base context:\n{context}\n\n"
                    f"Customer question:\n{question}"
                ),
            },
        ],
        temperature=0,
        max_completion_tokens=160,
        reasoning_effort="none",
    )
    answer = result.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Knowledge-base answer generation returned an empty response")
    answer = answer.strip()
    if answer == NO_SUPPORTED_ANSWER:
        return None
    return answer

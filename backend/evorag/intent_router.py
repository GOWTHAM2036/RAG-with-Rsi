"""Lightweight, CPU-only deterministic conversational intent router for EvoRAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .query_analysis import analyze_query
from .rag_types import (
    ChatMode,
    ConversationMessage,
    IntentKind,
    ResponseRoute,
)

_GREETING_EXACT = frozenset(
    {
        "hi",
        "hii",
        "hello",
        "hey",
        "hiya",
        "yo",
        "sup",
        "greetings",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
        "hey there",
        "hi evorag",
        "hello evorag",
        "hey evorag",
    }
)
_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi|hello|hey|hiya|greetings|good\s+(?:morning|afternoon|evening))(?:\s+(?:there|evorag))?[\s,!:;\-]+",
    re.IGNORECASE,
)
_FAREWELL_EXACT = frozenset(
    {
        "bye",
        "goodbye",
        "good bye",
        "see you",
        "see ya",
        "cya",
        "take care",
        "farewell",
        "later",
        "talk later",
    }
)
_GRATITUDE_EXACT = frozenset(
    {
        "thanks",
        "thank you",
        "thank you very much",
        "thanks a lot",
        "many thanks",
        "thx",
        "ty",
        "appreciate it",
        "much appreciated",
    }
)
_IDENTITY_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|tell\s+me\s+about\s+yourself|introduce\s+yourself)\b[\s?.!]*$",
    re.IGNORECASE,
)
_HELP_RE = re.compile(
    r"^(?:help|help\s+me|what\s+can\s+you\s+do|what\s+do\s+you\s+do|how\s+do\s+i\s+use\s+(?:this|evorag)|what\s+are\s+your\s+capabilities)\b[\s?.!]*$",
    re.IGNORECASE,
)
_DOC_INVENTORY_RE = re.compile(
    r"\b(?:what\s+(?:are\s+)?(?:the\s+)?documents\s+(?:are\s+)?available|"
    r"which\s+documents\s+(?:are\s+)?(?:available|uploaded|indexed|stored)|"
    r"(?:list|show|get)\s+(?:my\s+|all\s+|the\s+)?(?:uploaded\s+)?(?:documents|files)|"
    r"document\s+inventory|how\s+many\s+(?:documents|chunks|embeddings)\s+(?:are\s+)?(?:stored|indexed|available)|"
    r"(?:chunk|embedding)\s+(?:count|counts|stats|statistics|status)|"
    r"what\s+files\s+(?:are\s+)?(?:uploaded|available))\b",
    re.IGNORECASE,
)
_MODEL_STATUS_RE = re.compile(
    r"\b(?:which|what)\s+models\s+(?:are\s+)?(?:installed|available|loaded)|"
    r"model\s+(?:availability|status|inventory)|installed\s+models\b",
    re.IGNORECASE,
)
_SYSTEM_RESOURCES_RE = re.compile(
    r"\b(?:how\s+much\s+(?:ram|memory|vram|disk)(?:\s+is\s+available)?|"
    r"available\s+(?:ram|memory|vram|disk)|"
    r"system\s+resource(?:s)?(?:\s+(?:info|information|status))?|"
    r"hardware\s+(?:info|status))\b",
    re.IGNORECASE,
)
_RSI_STATUS_RE = re.compile(
    r"\b(?:(?:current\s+)?rsi\s+(?:config|configuration|status|cycles|version|history)|"
    r"recursive\s+self[- ]improvement\s+(?:config|configuration|status))\b",
    re.IGNORECASE,
)
_EVAL_HISTORY_RE = re.compile(
    r"\b(?:(?:evaluation|experiment|benchmark)\s+(?:history|runs|results|status)|"
    r"what\s+experiments\s+have\s+been\s+run)\b",
    re.IGNORECASE,
)
_CONFIG_STATUS_RE = re.compile(
    r"\b(?:(?:current\s+)?(?:configuration|config|settings)\s+status|"
    r"what\s+is\s+the\s+current\s+(?:configuration|config))\b",
    re.IGNORECASE,
)
_SUMMARIZE_RE = re.compile(
    r"\b(?:summarize|summarise|summary|tl;?dr|overview\s+of\s+(?:my|the)\s+(?:doc|document|documents|file|files|corpus))\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"\b(?:compare|comparison|difference\s+between|differences\s+between|versus|vs\.?)\b",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:previous\s+(?:answer|response|message)|last\s+(?:answer|response|message)|"
    r"what\s+did\s+you\s+mean|mean\s+by\s+that|elaborate\s+on\s+(?:that|it)|"
    r"explain\s+(?:that|it|more|further|the\s+previous)|clarify\s+(?:that|it)|"
    r"tell\s+me\s+more\s+about\s+(?:that|it)|follow\s*up)\b",
    re.IGNORECASE,
)
_DOC_DOMAIN_RE = re.compile(
    r"\b(?:document|documents|doc|docs|file|files|corpus|knowledge\s+base|uploaded|"
    r"source|sources|citation|citations|chunk|chunks|evorag|sqlite|wal|bm25|rrf|"
    r"dense|sparse|hybrid|embedding|embeddings|retrieval|rag|reflection|rsi|endpoint|api)\b",
    re.IGNORECASE,
)
_GENERAL_CHAT_RE = re.compile(
    r"^(?:tell\s+me\s+a\s+joke|what\s+is\s+\d+\s*[+\-*/]\s*\d+|how\s+are\s+you|what'?s\s+the\s+weather)\b",
    re.IGNORECASE,
)

DIRECT_INTENTS: frozenset[IntentKind] = frozenset(
    {"GREETING", "FAREWELL", "GRATITUDE", "IDENTITY", "HELP"}
)


@dataclass(frozen=True)
class IntentDecision:
    intent: IntentKind
    route: ResponseRoute
    stripped_query: str
    is_substantive: bool


def _clean_exact(text: str) -> str:
    return re.sub(r"[!?.,:;]+$", "", text.strip().lower()).strip()


def classify_intent(
    question: str,
    *,
    chat_mode: ChatMode = "auto",
    has_history: bool = False,
) -> IntentDecision:
    """Classify user input deterministically without invoking any LLM or retrieval."""
    raw = question.strip()
    exact = _clean_exact(raw)

    # 1. Pure conversational intents (allowed in all chat modes without retrieval)
    if exact in _GREETING_EXACT:
        return IntentDecision("GREETING", "direct_conversational", raw, False)
    if exact in _FAREWELL_EXACT:
        return IntentDecision("FAREWELL", "direct_conversational", raw, False)
    if exact in _GRATITUDE_EXACT:
        return IntentDecision("GRATITUDE", "direct_conversational", raw, False)
    if _IDENTITY_RE.match(raw):
        return IntentDecision("IDENTITY", "direct_conversational", raw, False)
    if _HELP_RE.match(raw):
        return IntentDecision("HELP", "direct_conversational", raw, False)

    # Strip leading greeting only for intent inspection; never discard user terms/numbers.
    remainder = _GREETING_PREFIX_RE.sub("", raw).strip()
    if remainder and remainder != raw:
        rem_exact = _clean_exact(remainder)
        if rem_exact in _FAREWELL_EXACT:
            return IntentDecision("FAREWELL", "direct_conversational", raw, False)
        if rem_exact in _GRATITUDE_EXACT:
            return IntentDecision("GRATITUDE", "direct_conversational", raw, False)
        if _IDENTITY_RE.match(remainder):
            return IntentDecision("IDENTITY", "direct_conversational", raw, False)
        if _HELP_RE.match(remainder):
            return IntentDecision("HELP", "direct_conversational", raw, False)

    inspection_text = remainder or raw
    # Reuse existing query analyzer so technical tokens, numbers, and negation are preserved.
    analyzed = analyze_query(inspection_text)
    if not analyzed.is_valid:
        return IntentDecision("UNKNOWN", "knowledge_rag", raw, False)

    # 1b. Deterministic system & repository capability routes (no LLM required)
    if _DOC_INVENTORY_RE.search(inspection_text):
        return IntentDecision("DOCUMENT_INVENTORY", "system_capability", inspection_text, True)
    if _MODEL_STATUS_RE.search(inspection_text):
        return IntentDecision("MODEL_STATUS", "system_capability", inspection_text, True)
    if _SYSTEM_RESOURCES_RE.search(inspection_text):
        return IntentDecision("SYSTEM_RESOURCES", "system_capability", inspection_text, True)
    if _RSI_STATUS_RE.search(inspection_text):
        return IntentDecision("RSI_STATUS", "system_capability", inspection_text, True)
    if _EVAL_HISTORY_RE.search(inspection_text):
        return IntentDecision("EVALUATION_HISTORY", "system_capability", inspection_text, True)
    if _CONFIG_STATUS_RE.search(inspection_text):
        return IntentDecision("CONFIGURATION_STATUS", "system_capability", inspection_text, True)

    # 2. Explicit document / analytical intents
    if _SUMMARIZE_RE.search(inspection_text):
        route: ResponseRoute = (
            "general_conversation" if chat_mode == "general_chat" else "knowledge_rag"
        )
        return IntentDecision("DOCUMENT_SUMMARIZATION", route, inspection_text, True)

    if _COMPARE_RE.search(inspection_text):
        route = "general_conversation" if chat_mode == "general_chat" else "knowledge_rag"
        return IntentDecision("DOCUMENT_COMPARISON", route, inspection_text, True)

    # 3. Conversational follow-up referencing prior turn
    norm_tokens = analyzed.normalized_query.lower().split()
    if _FOLLOWUP_RE.search(inspection_text) or (
        has_history
        and len(norm_tokens) <= 4
        and (
            bool(analyzed.ambiguous_pronouns)
            or any(t in {"that", "it", "why", "more", "elaborate", "clarify"} for t in norm_tokens)
        )
    ):
        return IntentDecision(
            "CONVERSATIONAL_FOLLOWUP", "conversation_followup", inspection_text, True
        )

    # 4. Knowledge query vs General conversation
    if _DOC_DOMAIN_RE.search(inspection_text):
        route = "general_conversation" if chat_mode == "general_chat" else "knowledge_rag"
        return IntentDecision("KNOWLEDGE_QUERY", route, inspection_text, True)

    if chat_mode == "knowledge_base":
        return IntentDecision("KNOWLEDGE_QUERY", "knowledge_rag", inspection_text, True)

    if chat_mode == "general_chat" or _GENERAL_CHAT_RE.search(inspection_text):
        return IntentDecision("GENERAL_CONVERSATION", "general_conversation", inspection_text, True)

    # Default in auto mode: substantive questions route to grounded RAG.
    return IntentDecision("KNOWLEDGE_QUERY", "knowledge_rag", inspection_text, True)


def build_direct_response(intent: IntentKind) -> str:
    """Return a deterministic, citation-free response for simple conversational intents."""
    if intent == "GREETING":
        return "Hello! How can I help you today?"
    if intent == "FAREWELL":
        return "Goodbye! Feel free to return whenever you have more questions."
    if intent == "GRATITUDE":
        return "You're welcome! Let me know if there is anything else I can help you with."
    if intent == "IDENTITY":
        return (
            "I'm EvoRAG, an AI research assistant designed to retrieve, analyze, and verify "
            "information from your knowledge base."
        )
    if intent == "HELP":
        return (
            "I can search your uploaded documents, synthesize grounded answers with verified "
            "citations, compare concepts across your knowledge base, summarize documents, and "
            "run adaptive retrieval or self-reflection checks."
        )
    return "Hello! How can I help you today?"


def resolve_followup_query(
    question: str,
    history: tuple[ConversationMessage, ...],
    *,
    chat_mode: ChatMode = "auto",
) -> tuple[str, bool]:
    """Resolve conversational follow-ups using bounded history without blindly repeating answers.

    Returns (resolved_query, needs_retrieval).
    """
    if not history:
        return question, chat_mode != "general_chat"

    last_user = next((m.content for m in reversed(history) if m.role == "user"), "")
    last_assistant = next((m.content for m in reversed(history) if m.role == "assistant"), "")

    # If the previous turn was a greeting/identity/help, treat follow-up as conversational.
    if last_user and classify_intent(last_user, chat_mode=chat_mode).intent in DIRECT_INTENTS:
        return question, False

    anchor = last_user or last_assistant[:200]
    resolved = f"{question} (context: {anchor[:240]})" if anchor else question
    needs_retrieval = chat_mode != "general_chat"
    return resolved, needs_retrieval

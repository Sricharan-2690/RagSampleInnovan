"""
AGENT EXECUTOR MODULE
---------------------
Runs the LangChain Agent, manages chat history, extracts intermediate steps
(tool call logs and execution traces), and structures final responses with citations.
"""

import contextvars
import re
from typing import Dict, Any, List, Optional, Tuple
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
try:
    from langchain.agents import AgentExecutor
except (ImportError, AttributeError):
    from langchain_classic.agents import AgentExecutor
from agentic_rag.agent import create_rag_agent
from agentic_rag.tools import get_all_tools, CURRENT_COLLECTION


class RAGAgentRunner:
    """
    Runner class that initializes and manages the AgentExecutor instance.
    """

    def __init__(self):
        self.tools = get_all_tools()
        self.agent, _ = create_rag_agent(self.tools)
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
            max_iterations=6,
            # Called before every LLM step: keeps the prompt under the Groq limit
            # by shortening/dropping older tool results (see trim_steps_to_budget).
            trim_intermediate_steps=trim_steps_to_budget,
        )

    def run(self, user_input: str, chat_history: List = None,
            collection: Optional[str] = None,
            trace_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Executes a user question through the Agentic RAG pipeline.

        Parameters
        ----------
        user_input : str
            The question or command from the user.
        chat_history : list, optional
            Prior turns of this chat, oldest first. Either LangChain messages or
            {"role": "user"|"assistant", "content": str} dicts (as stored in
            chat_store). Only the last MAX_HISTORY_MESSAGES are sent.
        collection : str, optional
            Qdrant collection to search for this run (the chat's collection).

        Returns
        -------
        dict
            {
                "output": str,               # Final answer
                "intermediate_steps": list,  # Tool execution trace (raw)
                "tool_trace": list[dict],    # JSON-safe {"tool","input","output"}
                "tools_used": list[str]      # Names of tools invoked
            }
        """
        history = to_langchain_history(chat_history or [])

        # Whatever is left of the prompt budget after the fixed parts
        # (system prompt + tool schemas, chat history, the question) is what
        # tool results may use on each step.
        fixed = BASE_PROMPT_TOKENS + estimate_tokens(user_input) + sum(
            estimate_tokens(m.content) for m in history)
        budget_token = _STEP_BUDGET.set(max(PROMPT_TOKEN_BUDGET - fixed, MIN_STEP_BUDGET))

        token = CURRENT_COLLECTION.set(collection) if collection else None
        try:
            # LangChain traces this automatically in LangSmith as "agent_turn":
            # every ChatGroq inference (prompt, tool-call decision, tokens), every
            # tool call (input/output) and, inside search_knowledge_base, the
            # "search (total)" retrieval spans.
            response = self.executor.invoke(
                {"input": user_input, "chat_history": history},
                config={
                    "run_name": "agent_turn",
                    "tags": ["agent", "streamlit"],
                    "metadata": {
                        "collection": collection,
                        "history_messages": len(history),
                        **(trace_metadata or {}),
                    },
                },
            )
        finally:
            if token is not None:
                CURRENT_COLLECTION.reset(token)
            _STEP_BUDGET.reset(budget_token)

        output_text = strip_stray_citations(response.get("output", ""))
        steps = response.get("intermediate_steps", [])

        # Collect tool names invoked during execution
        tools_used = []
        tool_trace = []
        for action, observation in steps:
            tool_name = getattr(action, "tool", "Tool")
            if tool_name not in tools_used:
                tools_used.append(tool_name)
            tool_input = getattr(action, "tool_input", "")
            tool_trace.append({
                "tool": tool_name,
                "input": tool_input if isinstance(tool_input, (str, dict)) else str(tool_input),
                "output": str(observation),
            })

        return {
            "output": output_text,
            "intermediate_steps": steps,
            "tool_trace": tool_trace,
            "tools_used": tools_used
        }


# -----------------------------
# Answer clean-up
# -----------------------------
# gpt-oss was trained with a browsing tool that cites as 【1†L1-L9】. It keeps
# writing these markers even though they point to nothing here; our own
# citations are "(Page X)", which this leaves untouched.
# [^\S\n] = any whitespace except a newline, including the narrow no-break
# space ( ) gpt-oss puts before these markers.
_STRAY_CITATION = re.compile(r"[^\S\n]*【[^】\n]*】")


def strip_stray_citations(text: str) -> str:
    return _STRAY_CITATION.sub("", text) if isinstance(text, str) else text


# -----------------------------
# Token budget
# -----------------------------
# Groq's free tier rejects any single request over 8,000 tokens (and limits each
# key to 8,000 tokens per minute). The agent re-sends every earlier tool result
# on each step, so without a budget a few searches overflow it. We keep each
# prompt under PROMPT_TOKEN_BUDGET, leaving room for the model's reasoning and answer.
PROMPT_TOKEN_BUDGET = 5500
BASE_PROMPT_TOKENS = 750      # system prompt + 3 tool schemas (measured ~600) + margin
STEP_OVERHEAD_TOKENS = 120    # the tool-call message that goes with each result
MIN_STEP_BUDGET = 1500
HISTORY_TOKEN_BUDGET = 1500   # newest chat turns that fit are kept
CHARS_PER_TOKEN = 3.5         # conservative estimate (measured ~4 for this text)

_STEP_BUDGET: contextvars.ContextVar[int] = contextvars.ContextVar("STEP_BUDGET", default=3500)

BUDGET_NOTE = ("\n\n[Note: the token budget for this answer is nearly used up. "
               "Answer now from the results above; do not search again.]")
SHORTENED_PREFIX = "[Earlier search result shortened to save tokens. It contained:]"


def estimate_tokens(text) -> int:
    return int(len(str(text or "")) / CHARS_PER_TOKEN) + 1


def _step_cost(observation) -> int:
    return estimate_tokens(observation) + STEP_OVERHEAD_TOKENS


def _shorten_observation(observation) -> str:
    """Keeps each chunk's header (source, pages, heading) and its first sentence,
    so page citations survive while ~85% of the tokens are freed."""
    text = str(observation)
    if text.startswith(SHORTENED_PREFIX):
        return text
    lines = []
    for block in text.split("\n\n---\n\n"):
        header, _, body = block.partition("\n")
        if header.startswith("[Chunk"):
            lines.append(f"{header} {' '.join(body.split())[:160]}…")
    if not lines:
        lines = [" ".join(text.split())[:400] + "…"]
    return SHORTENED_PREFIX + "\n" + "\n".join(lines)


def _call_group(action) -> int:
    """Steps from one LLM message (parallel tool calls) must be kept or dropped
    together, otherwise the API sees a tool call without its result."""
    log = getattr(action, "message_log", None)
    return id(log[0]) if log else id(action)


def trim_steps_to_budget(steps: List[Tuple[Any, str]]) -> List[Tuple[Any, str]]:
    """Runs before every LLM step (AgentExecutor.trim_intermediate_steps).
    Only changes what is SENT to the model; the full results stay in the UI trace.
      1. fits -> unchanged
      2. shorten older results (keep headers + first sentence of each chunk)
      3. still too big -> drop the oldest tool calls
      4. still too big -> cut the newest result to fit
    Whenever anything was trimmed, the agent is told to answer now."""
    budget = _STEP_BUDGET.get()
    steps = list(steps)
    total = sum(_step_cost(obs) for _, obs in steps)
    if total <= budget:
        return steps

    for i in range(len(steps) - 1):
        if total <= budget:
            break
        action, obs = steps[i]
        short = _shorten_observation(obs)
        total -= _step_cost(obs) - _step_cost(short)
        steps[i] = (action, short)

    while total > budget and len({_call_group(a) for a, _ in steps}) > 1:
        group = _call_group(steps[0][0])
        dropped = [s for s in steps if _call_group(s[0]) == group]
        steps = [s for s in steps if _call_group(s[0]) != group]
        total -= sum(_step_cost(obs) for _, obs in dropped)

    action, obs = steps[-1]
    budget -= estimate_tokens(BUDGET_NOTE)
    if total > budget:
        room = budget - (total - _step_cost(obs)) - STEP_OVERHEAD_TOKENS
        keep_chars = max(int(room * CHARS_PER_TOKEN), 800)
        obs = str(obs)[:keep_chars] + " […]"
    steps[-1] = (action, str(obs) + BUDGET_NOTE)
    print(f"[Agent] Tool results trimmed to fit the token budget (~{budget} tokens for results).")
    return steps


def describe_agent_error(error: Exception) -> str:
    """Turns Groq limit errors into a message a user can act on."""
    text = str(error)
    if "413" in text or "Request too large" in text:
        return ("⚠️ This question needed more text than the Groq free tier allows in one "
                "request (8,000 tokens). Try a more specific question, or start a new chat "
                "if this one is long.")
    if "429" in text or "rate_limit" in text or "tokens per minute" in text.lower():
        return ("⚠️ The Groq rate limit was reached (8,000 tokens per minute on the free "
                "tier). Wait about a minute and ask again.")
    return f"❌ Error running agent: {text}"


# How many prior messages (user + assistant) the agent sees. ~5 exchanges keeps
# follow-ups working; HISTORY_TOKEN_BUDGET caps their size.
MAX_HISTORY_MESSAGES = 10


def to_langchain_history(chat_history: List) -> List[BaseMessage]:
    messages: List[BaseMessage] = []
    for m in chat_history[-MAX_HISTORY_MESSAGES:]:
        if isinstance(m, BaseMessage):
            messages.append(m)
        elif m.get("role") == "user":
            messages.append(HumanMessage(content=m["content"]))
        elif m.get("role") == "assistant" and not m["content"].startswith(("❌", "⚠️")):
            messages.append(AIMessage(content=m["content"]))

    # Keep the newest messages that fit in the history budget.
    kept, used = [], 0
    for msg in reversed(messages):
        cost = estimate_tokens(msg.content)
        if used + cost > HISTORY_TOKEN_BUDGET:
            break
        kept.append(msg)
        used += cost
    return list(reversed(kept))


# Singleton instance helper
_runner_instance = None

def get_agent_runner() -> RAGAgentRunner:
    """Returns or initializes the shared RAGAgentRunner instance."""
    global _runner_instance
    if _runner_instance is None:
        _runner_instance = RAGAgentRunner()
    return _runner_instance

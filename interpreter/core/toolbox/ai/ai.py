"""Asking the session's model a side question, including over text too long for one request.

`chat` is one question, one answer. `query` and `summarize` are map-reduce:
split the text, ask the same thing of every piece, then merge the answers
until one is left. All three talk to the model directly and leave the
conversation alone.
"""

from concurrent.futures import ThreadPoolExecutor

CHUNK_TOKENS = 2000
CHUNK_OVERLAP = 50
# A local model serves one request at a time anyway, and a remote one has rate
# limits; unbounded threads bought nothing but a burst.
MAX_PARALLEL_REQUESTS = 4
# Merge rounds within ONE query()/summarize() call; nothing to do with how many
# turns the agent takes. Every round at least halves the number of answers (the
# reduce step pairs them when packing would not), so twelve rounds merges 4,096
# chunks, about eight million tokens of input. It exists so a bug here can
# never be an endless stream of paid requests again.
MAX_REDUCE_ROUNDS = 12


def _measure(llm):
    """A function giving the size of a string in tokens, or roughly so."""
    try:
        import tiktoken

        encoding = tiktoken.encoding_for_model(llm.model)
        return lambda text: len(encoding.encode(text))
    except Exception:
        # Unknown model or no tokenizer: four characters per token is close
        # enough for deciding where to cut.
        return lambda text: len(text) // 4 + 1


def split_into_chunks(text, tokens, llm, overlap):
    """`text` in pieces of about `tokens` tokens, each overlapping the last by `overlap`."""
    try:
        import tiktoken

        encoding = tiktoken.encoding_for_model(llm.model)
        encoded = encoding.encode(text)
        return [encoding.decode(encoded[start : start + tokens]) for start in range(0, len(encoded), tokens - overlap)]
    except Exception:
        size, step = tokens * 4, (tokens - overlap) * 4
        return [text[start : start + size] for start in range(0, len(text), step)]


def chunk_responses(responses, tokens, llm):
    """Pack answers, in order, into as few groups of at most `tokens` tokens as will hold them.

    An answer too big to share a group gets one to itself.
    """
    size = _measure(llm)
    groups, current, used = [], [], 0
    for response in responses:
        cost = size(response)
        if current and used + cost > tokens:
            groups.append("\n\n".join(current))
            current, used = [], 0
        current.append(response)
        used += cost
    if current:
        groups.append("\n\n".join(current))
    return groups


def ask(llm, system_message, user_message):
    """One question to the model, outside the conversation. Returns its answer as text.

    Goes through the same auxiliary path as a compaction summary: no tools, no
    code-execution instructions, and the reply is taken as plain text, so a
    fenced block in an answer is part of the answer and not something to run.

    This replaces `fast_llm`, which got its isolation by swapping the live
    session's messages and system prompt, calling `interpreter.chat()`, and
    swapping them back. Run from a thread pool, as it was, several threads
    swapped the same two attributes at once; and `chat()` is the whole agent
    loop, so a chunk whose answer contained a code block had it executed.
    """
    messages = [
        {"role": "system", "type": "message", "content": system_message},
        {"role": "user", "type": "message", "content": user_message},
    ]
    return "".join(
        chunk.get("content") or ""
        for chunk in llm.run(messages, auxiliary_summary_request=True)
        if chunk.get("type") == "message" and chunk.get("format") != "reasoning"
    ).strip()


fast_llm = ask  # the old name


def _ask_each(llm, system_message, texts):
    """`ask` for every text, a few at a time, answers in the same order."""
    if len(texts) == 1:
        return [ask(llm, system_message, texts[0])]
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as executor:
        return list(executor.map(lambda text: ask(llm, system_message, text), texts))


def query_map_chunks(chunks, llm, query):
    """Ask `query` of every chunk."""
    return _ask_each(llm, query, chunks)


def query_reduce_chunks(responses, llm, chunk_size, query):
    """Merge the answers, round by round, until one is left.

    The loop this replaces tested `len(responses) > 1` and never assigned to
    `responses`: with two or more answers it ran forever, making requests the
    whole time, and with exactly one it skipped the loop and returned a
    variable that had never been set.
    """
    responses = [response for response in responses if response]
    if not responses:
        return ""
    for _ in range(MAX_REDUCE_ROUNDS):
        if len(responses) == 1:
            return responses[0]
        groups = chunk_responses(responses, chunk_size, llm)
        if len(groups) > (len(responses) + 1) // 2:
            # Packing by size did not at least halve the list: answers just
            # over half a group each leave it one shorter per round, and
            # answers bigger than a group leave it no shorter at all. Pair
            # them up instead. A request somewhat over the group size is fine;
            # a merge that needs a round per answer is not.
            groups = ["\n\n".join(responses[index : index + 2]) for index in range(0, len(responses), 2)]
        responses = [response for response in _ask_each(llm, query, groups) if response] or [""]
    return "\n\n".join(responses)


class Ai:
    """
    Provides AI capabilities for text processing, chat, and summarization.

    This class offers methods to interact with the language model for various text-based tasks
    including chatting, querying specific information, and generating summaries.

    Attributes:
        toolbox: The parent Toolbox instance this AI is attached to
    """

    def __init__(self, toolbox):
        """
        Initialize an AI instance.

        Args:
            toolbox: The parent Toolbox instance this AI will be attached to.
                     Provides access to the interpreter, LLM, and other toolbox capabilities.

        Example:
            This is typically instantiated automatically when creating a Toolbox instance:
            ```python
            from interpreter import interpreter
            interpreter.toolbox.ai  # Created internally
            ```
        """
        self.toolbox = toolbox

    def chat(self, text, base64=None):
        """
        Conducts a simple chat interaction with the AI.

        This method creates a fresh chat context with minimal system instructions,
        useful for getting direct responses without the full toolbox API context.

        Args:
            text (str): The message to send to the AI
            base64 (str, optional): Base64-encoded image data to include with the message

        Returns:
            str: The AI's response text

        Example:
            ```python
            response = toolbox.ai.chat("What is the capital of France?")
            print(response)  # "The capital of France is Paris."
            ```
        """
        messages = [
            {
                "role": "system",
                "type": "message",
                "content": "You are a helpful AI assistant.",
            },
            {"role": "user", "type": "message", "content": text},
        ]
        if base64:
            messages.append({"role": "user", "type": "image", "format": "base64", "content": base64})
        response = ""
        for chunk in self.toolbox.interpreter.llm.run(messages):
            if "content" in chunk:
                response += chunk.get("content")
        return response

    def query(self, text, query, custom_reduce_query=None):
        """
        Processes large text by breaking it into chunks and querying each chunk.

        This method uses a map-reduce approach to handle large texts:
        1. Splits text into overlapping chunks
        2. Queries each chunk in parallel
        3. Combines the responses into a single coherent answer

        Args:
            text (str): The large text to analyze
            query (str): The system message/query to apply to each chunk
            custom_reduce_query (str, optional): Custom query for the reduction phase.
                                               If None, uses the same query as chunk processing.

        Returns:
            str: The final processed response

        Example:
            ```python
            text = "... very long document ..."
            query = "Extract all dates mentioned in the text"
            result = toolbox.ai.query(text, query)
            ```
        """
        if custom_reduce_query == None:
            custom_reduce_query = query

        if not text or not text.strip():
            return ""  # nothing to ask about, so no request is made

        llm = self.toolbox.interpreter.llm
        chunks = split_into_chunks(text, CHUNK_TOKENS, llm, CHUNK_OVERLAP)

        # (Map) Query each chunk
        responses = query_map_chunks(chunks, llm, query)

        # (Reduce) Merge the answers. One chunk has one answer and needs none.
        return query_reduce_chunks(responses, llm, CHUNK_TOKENS, custom_reduce_query)

    def summarize(self, text):
        """
        Generates a concise summary of the provided text.

        Uses the query method internally with pre-configured prompts optimized for
        summarization. Handles large texts by chunking and then combining summaries.

        Args:
            text (str): The text to summarize

        Returns:
            str

        Example:
            ```python
            long_article = "... very long article ..."
            summary = toolbox.ai.summarize(long_article)
            print(summary)  # "This article discusses..."
            ```
        """
        query = "You are a highly skilled AI trained in language comprehension and summarization. I would like you to read the following text and summarize it into a concise abstract paragraph. Aim to retain the most important points, providing a coherent and readable summary that could help a person understand the main points of the discussion without needing to read the entire text. Please avoid unnecessary details or tangential points."
        custom_reduce_query = "You are tasked with taking multiple summarized texts and merging them into one unified and concise summary. Maintain the core essence of the content and provide a clear and comprehensive summary that encapsulates all the main points from the individual summaries."
        return self.query(text, query, custom_reduce_query)

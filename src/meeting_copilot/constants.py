"""Values that several modules, and the web UI, must agree on: one name for each meaning.

The web UI repeats the text limits in ``web/api.mjs`` for its input fields; a test keeps the
two equal. The server checks them either way.
"""

MIB = 2**20  # bytes in a mebibyte: settings give sizes in MB, checks count bytes

SAMPLE_RATE = 16_000  # Hz, mono float32: what the VAD and every speech engine take

MAX_TITLE_CHARS = 200  # a meeting's title or a document's name
MAX_QUESTION_CHARS = 1000  # a question to the knowledge base
MAX_QUERY_CHARS = 1000  # a search query; longer ones are cut, the search debugger refuses them
MAX_ISSUE_TITLE_CHARS = 120  # a GitHub issue drafted from an action item
MAX_REASON_CHARS = 1000  # why a created issue is rolled back
MAX_SPEAKER_CHARS = 40  # a name for a voice; a citation's speaker label holds as much
MAX_SECTION_CHARS = 200  # a chunk's heading path: it is shown, and quoted in every prompt

ID_HEX_CHARS = 12  # job and live session ids: 48 random bits, plenty for one server

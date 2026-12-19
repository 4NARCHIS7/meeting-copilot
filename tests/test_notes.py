"""Notes on files and folders: one code, English for the command line, Russian for the UI."""

from meeting_copilot import notes
from meeting_copilot.notes import Note
from meeting_copilot.ui_text import FOLDER_FAILED, NOTE_TEXTS, file_reason, folder_error, note_text


def test_every_code_has_a_russian_text():
    assert set(NOTE_TEXTS) == set(notes.TEXTS)


def test_numbers_and_details_in_both_languages():
    retry = Note("retry", 1, 3)
    assert str(retry) == "attempt 1 of 3, tried again next pass"
    assert note_text(retry) == "попытка 1 из 3, следующая при следующей проверке"
    gone = Note("folder_unavailable", detail="No such file or directory")
    assert str(gone) == "folder unavailable (No such file or directory)"
    assert folder_error([gone]) == "Папка недоступна (No such file or directory)"


def test_an_unreadable_file_keeps_its_message_in_english_only():
    broken = Note("damaged", detail="not a zip file")
    assert str(broken) == "not a zip file"
    assert note_text(broken) == "файл повреждён, прочитать его не удалось"
    assert note_text(Note("something_new")) == "файл не удалось прочитать"


def test_stored_as_json_and_read_back():
    found = [Note("timeout", detail="took longer than 60 s"), Note("gave_up", 3)]
    text = notes.dump(found)
    assert notes.load(text) == found and "null" not in text
    assert notes.english(found) == "took longer than 60 s; failed 3 times in a row"
    assert notes.dump([]) is None and notes.english([]) is None and notes.load(None) == []


def test_without_codes_the_ui_names_the_status():
    assert file_reason("skipped", []) == "пропущен"
    assert file_reason("indexed", [Note("hidden_rows", 2)]) == "скрытые строки не прочитаны: 2"
    assert folder_error([]) == FOLDER_FAILED

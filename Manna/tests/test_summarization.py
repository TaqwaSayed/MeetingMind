import json
import sys

from config import HERE, ROOT, Settings, settings
from summarization import bart_summarizer, evaluate, loader, textrank, writer
import main_summarization


def write_meeting(path, meeting_id="TEST001a", paragraphs=None, transcript="", extra=None):
    data = {"meeting_id": meeting_id, "transcript": transcript}
    if paragraphs is not None:
        data["paragraphs"] = paragraphs
    data.update(extra or {})
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def paragraphs(*turns):
    return [{"paragraph_id": "P%04d" % (i + 1), "speaker_id": speaker, "text": text}
            for i, (speaker, text) in enumerate(turns)]


SENTENCES = [
    "The project manager opened the meeting with the agenda for today.",
    "We discussed the budget and the price point of the remote control.",
    "The group looked at the design of the buttons and the plastic shell.",
    "Everyone agreed the interface should be simple for the final user.",
    "The next meeting will cover the functional design of the product.",
]


# ---------------------------------------------------------------- loader

def test_load_meeting_uses_paragraphs_and_splits_sentences(tmp_path):
    path = write_meeting(tmp_path / "TEST001a.json",
                         paragraphs=paragraphs(("SPEAKER_00", "Hello there. How are you?"),
                                               ("SPEAKER_01", "I am fine.")))
    meeting = loader.load_meeting(path)
    assert meeting["id"] == "TEST001a"
    assert meeting["turns"] == [{"speaker": "SPEAKER_00", "text": "Hello there. How are you?"},
                                {"speaker": "SPEAKER_01", "text": "I am fine."}]
    assert [s["text"] for s in meeting["sentences"]] == ["Hello there.", "How are you?", "I am fine."]
    assert [s["speaker"] for s in meeting["sentences"]] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]


def test_load_meeting_cuts_a_run_on_turn_into_pieces_of_40_words(tmp_path):
    long_turn = " ".join("word%d" % i for i in range(95))
    path = write_meeting(tmp_path / "TEST001a.json", paragraphs=paragraphs(("SPEAKER_00", long_turn)))
    sentences = loader.load_meeting(path)["sentences"]
    assert [len(s["text"].split()) for s in sentences] == [40, 40, 15]
    assert " ".join(s["text"] for s in sentences).split() == long_turn.split()


def test_load_meeting_falls_back_to_the_transcript(tmp_path):
    path = write_meeting(tmp_path / "TEST001a.json", transcript="One sentence here. And another one.")
    meeting = loader.load_meeting(path)
    assert meeting["turns"] == [{"speaker": "", "text": "One sentence here. And another one."}]
    assert [s["text"] for s in meeting["sentences"]] == ["One sentence here.", "And another one."]


def test_load_meeting_drops_pieces_without_words(tmp_path):
    path = write_meeting(tmp_path / "TEST001a.json", paragraphs=paragraphs(("SPEAKER_00", "   "),
                                                                           ("SPEAKER_01", "Real words here.")))
    assert [s["text"] for s in loader.load_meeting(path)["sentences"]] == ["Real words here."]


def test_find_transcripts_sorted_and_skips_report_files(tmp_path):
    for name in ("ES2004b.json", "ES2004a.json", "diarization_report.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert [p.name for p in loader.find_transcripts(tmp_path)] == ["ES2004a.json", "ES2004b.json"]


def test_build_document_labels_each_speaker_change():
    sentences = [{"speaker": "SPEAKER_00", "text": "One."},
                 {"speaker": "SPEAKER_00", "text": "Two."},
                 {"speaker": "SPEAKER_01", "text": "Three."},
                 {"speaker": "", "text": "Four."}]
    assert loader.build_document(sentences) == "SPEAKER_00: One. Two. SPEAKER_01: Three. Four."


# ---------------------------------------------------------------- textrank

def test_words_of_drops_stopwords():
    assert textrank.words_of("The budget and the price point") == ["budget", "price", "point"]
    assert textrank.words_of("We don't know, okay?") == ["don't", "know"]


def test_textrank_respects_the_word_budget_and_keeps_the_original_order():
    sentences = [{"speaker": "SPEAKER_00", "text": text} for text in SENTENCES]
    summary, words = textrank.textrank_summary(sentences, max_words=40)
    assert words == len(summary.split())
    assert 0 < words <= 40
    positions = [summary.find(text) for text in SENTENCES if text in summary]
    assert positions == sorted(positions)


def test_textrank_is_deterministic():
    sentences = [{"speaker": "SPEAKER_00", "text": text} for text in SENTENCES]
    first = textrank.textrank_summary(sentences, max_words=120)
    second = textrank.textrank_summary(sentences, max_words=120)
    assert first == second


def test_textrank_ignores_pieces_shorter_than_five_words():
    sentences = [{"speaker": "SPEAKER_00", "text": "Too short."},
                 {"speaker": "SPEAKER_00", "text": "This one is long enough to be scored."}]
    summary, _ = textrank.textrank_summary(sentences, max_words=120)
    assert summary == "This one is long enough to be scored."


def test_textrank_returns_nothing_for_an_empty_meeting():
    assert textrank.textrank_summary([], max_words=120) == ("", 0)
    assert textrank.textrank_summary([{"speaker": "S", "text": "short"}], max_words=120) == ("", 0)


# ---------------------------------------------------------------- BART helpers (no model)

def test_chunk_text_breaks_on_sentence_ends():
    text = "One two three. Four five six. Seven eight nine."
    chunks = bart_summarizer.chunk_text(text, lambda piece: len(piece.split()), size=6)
    assert chunks == ["One two three. Four five six.", "Seven eight nine."]


def test_chunk_text_keeps_a_single_long_sentence_together():
    text = "One two three four five six seven."
    assert bart_summarizer.chunk_text(text, lambda piece: len(piece.split()), size=3) == [text]


def test_grounding_counts_the_summarys_content_words():
    assert bart_summarizer.grounding("the cat sat on a mat", "the cat sat on a mat") == 1.0
    assert bart_summarizer.grounding("cat mat", "the cat sat on a mat") == 1.0
    assert bart_summarizer.grounding("cat dog", "the cat sat on a mat") == 0.5
    assert bart_summarizer.grounding("the and", "anything") == 0.0


def test_made_up_names_flags_an_invented_name_inside_a_sentence():
    assert bart_summarizer.made_up_names("The team met in Paris yesterday.", "the team met yesterday") == ["Paris"]
    assert bart_summarizer.made_up_names("Paris is a city.", "a city") == []          # first word of a sentence
    assert bart_summarizer.made_up_names("They met Sarah in Paris.", "sarah paris") == []


def test_keep_piece_drops_low_grounding_and_invented_names():
    chunk = "The team discussed the budget and the price of the remote."
    assert bart_summarizer.keep_piece("The team discussed the budget.", chunk)[0] is True
    assert bart_summarizer.keep_piece("Unrelated words about cooking pasta.", chunk)[0] is False
    kept, _, invented = bart_summarizer.keep_piece("The team discussed the budget in Paris.", chunk)
    assert kept is False and invented == ["Paris"]


# ---------------------------------------------------------------- ROUGE

def test_read_reference_strips_the_four_headings(tmp_path):
    path = tmp_path / "TEST001a.txt"
    path.write_text("ABSTRACT\nThe group agreed on the budget.\n\nDECISIONS\nNA.\n\nACTIONS\n", encoding="utf-8")
    assert evaluate.read_reference(path) == "The group agreed on the budget. NA."


def test_rouge_scores_are_one_for_the_same_text(tmp_path):
    path = tmp_path / "TEST001a.txt"
    path.write_text("ABSTRACT\nThe group agreed on the budget for the remote.\n", encoding="utf-8")
    scores = evaluate.rouge_scores("The group agreed on the budget for the remote.", path)
    assert scores == {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}


def test_rouge_scores_are_rounded_to_four_places(tmp_path):
    path = tmp_path / "TEST001a.txt"
    path.write_text("The group agreed on the budget for the remote.\n", encoding="utf-8")
    scores = evaluate.rouge_scores("The group agreed on the price of the remote.", path)
    assert set(scores) == {"rouge1", "rouge2", "rougeL"}
    assert all(round(value, 4) == value for value in scores.values())
    assert 0.0 < scores["rouge1"] < 1.0


# ---------------------------------------------------------------- record and table

def test_bullets_are_capped_at_six():
    summary = " ".join("Sentence number %d has enough words." % i for i in range(1, 10))
    points = writer.bullets(summary)
    assert len(points) == 6
    assert points[0] == "Sentence number 1 has enough words."
    assert writer.bullets("") == []


def test_bullets_drop_sentences_shorter_than_four_words():
    summary = "One two three. Four five six seven. Okay. Nine ten eleven twelve."
    assert writer.bullets(summary) == ["Four five six seven.", "Nine ten eleven twelve."]


def test_build_record_matches_the_stage4_contract(tmp_path):
    transcript = ROOT / "shared" / "stage2_diarization" / "TEST001a.json"
    record = writer.build_record("TEST001a", transcript, ROOT, SENTENCES[0], {"rouge1": 0.2},
                                 "", {})
    assert list(record) == ["meeting_id", "stage", "source", "methods", "chosen_method",
                            "summary", "key_points"]
    assert record["meeting_id"] == "TEST001a"
    assert record["stage"] == "stage4_summaries"
    assert record["source"] == "shared/stage2_diarization/TEST001a.json"
    assert set(record["methods"]) == {"textrank", "bart"}
    assert record["methods"]["textrank"] == {"summary": SENTENCES[0], "rouge": {"rouge1": 0.2}}
    assert record["methods"]["bart"] == {"summary": "", "rouge": {}}
    assert record["chosen_method"] == "textrank"
    assert record["summary"] == SENTENCES[0]
    assert record["key_points"] == [SENTENCES[0]]


TR_TEXT = "The extractive summary keeps whole sentences from the meeting transcript."
BART_TEXT = "A generated summary rewrites the meeting in its own words. It is much shorter."


def test_chosen_method_is_bart_when_its_rougeL_is_higher():
    def record(bart_rouge, textrank_l=0.10):
        return writer.build_record("X", "X.json", ROOT, TR_TEXT, {"rougeL": textrank_l},
                                   BART_TEXT, bart_rouge)

    assert record({"rougeL": 0.20})["chosen_method"] == "bart"
    assert record({"rougeL": 0.20})["summary"] == BART_TEXT
    assert record({"rougeL": 0.10})["chosen_method"] == "textrank"
    assert record({"rougeL": 0.10})["summary"] == TR_TEXT
    assert record({})["chosen_method"] == "textrank"


def test_key_points_come_from_the_chosen_summary():
    bart_wins = writer.build_record("X", "X.json", ROOT, TR_TEXT, {"rougeL": 0.10},
                                    BART_TEXT, {"rougeL": 0.20})
    assert bart_wins["key_points"] == ["A generated summary rewrites the meeting in its own words.",
                                       "It is much shorter."]
    textrank_wins = writer.build_record("X", "X.json", ROOT, TR_TEXT, {"rougeL": 0.20},
                                        BART_TEXT, {"rougeL": 0.10})
    assert textrank_wins["key_points"] == [TR_TEXT]


def test_a_two_word_trailing_sentence_is_not_a_key_point():
    # the ES2004a case: the BART summary ends with "You know,", which is not a key point
    summary = "The team will work on a remote control. You know,"
    assert writer.bullets(summary) == ["The team will work on a remote control."]


def test_source_label_falls_back_to_an_absolute_path(tmp_path):
    outside = tmp_path / "elsewhere" / "X.json"
    assert writer.source_label(outside, ROOT) == outside.resolve().as_posix()


def test_results_rows_and_table_read_back_the_output_files(tmp_path):
    writer.write_record(writer.build_record("ES2004a", "a.json", ROOT, "one two three.", {"rouge1": 0.31,
                        "rouge2": 0.0223, "rougeL": 0.1476}, "bart words here.", {"rouge1": 0.2}), tmp_path)
    writer.write_record(writer.build_record("ES2004b", "b.json", ROOT, "four five.", {"rouge1": 0.1847},
                                            "", {}), tmp_path)
    rows = writer.results_rows(tmp_path)
    assert [(row["meeting"], row["method"]) for row in rows] == [
        ("ES2004a", "bart"), ("ES2004a", "textrank"), ("ES2004b", "textrank")]
    assert rows[0]["words"] == 3 and rows[0]["rouge1"] == 0.2
    table = writer.format_table(rows)
    assert table.splitlines()[0].split() == ["meeting", "method", "words", "rouge1", "rouge2", "rougeL"]
    assert "0.3100" in table
    assert writer.table_caption(rows) == "2 meetings, 3 rows"


def test_results_rows_on_a_missing_folder(tmp_path):
    assert writer.results_rows(tmp_path / "nope") == []
    assert writer.format_table([]) == "no results yet"


# ---------------------------------------------------------------- CLI

def test_cli_defaults_resolve_relative_to_the_repository_root():
    args = main_summarization.build_parser().parse_args([])
    assert args.transcripts == str(ROOT / "shared" / "stage2_diarization")
    assert args.references == str(HERE / "data" / "ami-summaries")
    assert args.output_dir == str(ROOT / "shared" / "stage4_summaries")
    assert args.method == "both" and args.only is None and args.max_words == 120
    assert Settings().max_words == 120 and settings.max_words == 120


def test_cli_only_takes_one_or_several_meeting_ids():
    parser = main_summarization.build_parser()
    assert parser.parse_args(["--only", "ES2004a"]).only == ["ES2004a"]
    assert parser.parse_args(["--only", "ES2004a", "ES2004b"]).only == ["ES2004a", "ES2004b"]
    assert parser.parse_args(["--method", "textrank"]).method == "textrank"


def test_cli_runs_textrank_and_summary_without_a_model(tmp_path, monkeypatch, capsys):
    transcripts, references, output = tmp_path / "s2", tmp_path / "refs", tmp_path / "s4"
    transcripts.mkdir()
    references.mkdir()
    write_meeting(transcripts / "TEST001a.json",
                  paragraphs=paragraphs(*[("SPEAKER_00", text) for text in SENTENCES]))
    (references / "TEST001a.txt").write_text("ABSTRACT\n" + " ".join(SENTENCES) + "\n", encoding="utf-8")

    argv = ["main_summarization.py", "--transcripts", str(transcripts), "--references", str(references),
            "--output-dir", str(output), "--method", "textrank"]
    monkeypatch.setattr(sys, "argv", argv)
    main_summarization.main()

    record = json.loads((output / "TEST001a.json").read_text(encoding="utf-8"))
    assert record["meeting_id"] == "TEST001a"
    assert record["chosen_method"] == "textrank"
    assert record["methods"]["bart"] == {"summary": "", "rouge": {}}
    assert record["methods"]["textrank"]["rouge"]["rouge1"] > 0.9
    assert record["key_points"]
    assert "TEST001a  textrank R1" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["main_summarization.py", "--summary", "--output-dir", str(output)])
    main_summarization.main()
    printed = capsys.readouterr().out
    assert "meeting" in printed and "TEST001a" in printed and "1 meeting, 1 row" in printed


def test_cli_reports_an_unknown_meeting_id(tmp_path, monkeypatch, capsys):
    transcripts = tmp_path / "s2"
    transcripts.mkdir()
    write_meeting(transcripts / "TEST001a.json", paragraphs=paragraphs(("SPEAKER_00", SENTENCES[0])))
    monkeypatch.setattr(sys, "argv", ["main_summarization.py", "--transcripts", str(transcripts),
                                      "--output-dir", str(tmp_path / "s4"), "--only", "NOPE"])
    main_summarization.main()
    assert "no transcript for NOPE" in capsys.readouterr().out
